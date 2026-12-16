package api

import (
	"net/http"
	"path/filepath"
	"strings"

	"github.com/sypra-labs/sypra-ai/internal/domain"
	"github.com/sypra-labs/sypra-ai/internal/finetune"
	"github.com/sypra-labs/sypra-ai/internal/store"
)

func (s *Server) jobs(w http.ResponseWriter, r *http.Request) {
	v, e := s.Store.Jobs(r.Context())
	respond(w, v, e)
}
func (s *Server) startJob(w http.ResponseWriter, r *http.Request) {
	var x struct {
		Name, BaseModel, DatasetPath, Method, Command string
		Parameters                                    map[string]any
	}
	if !decode(w, r, &x) {
		return
	}
	if x.Name == "" || x.BaseModel == "" || x.DatasetPath == "" {
		errJSON(w, 400, "name, baseModel, and datasetPath are required")
		return
	}
	if strings.HasPrefix(x.BaseModel, "cloud://") {
		errJSON(w, 400, "cloud chat models cannot be used for native local fine-tuning")
		return
	}
	if x.Parameters == nil {
		x.Parameters = map[string]any{}
	}
	if x.Method == "" {
		x.Method = "lora"
	}
	j := domain.TrainingJob{ID: id(), Name: x.Name, BaseModel: x.BaseModel, DatasetPath: x.DatasetPath, Method: x.Method, Parameters: x.Parameters, Status: "queued", CreatedAt: store.Now()}
	if x.Command == "" {
		if x.Method != "lora" && x.Method != "qlora" {
			errJSON(w, 400, "native fine-tuning supports lora or qlora")
			return
		}
		cfg := finetune.DefaultConfig()
		cfg.Method, cfg.ModelDir = x.Method, x.BaseModel
		if v, ok := x.Parameters["epochs"].(float64); ok {
			cfg.Epochs = int(v)
		}
		if v, ok := x.Parameters["batchSize"].(float64); ok {
			cfg.BatchSize, cfg.EvalBatchSize = int(v), int(v)
		}
		if v, ok := x.Parameters["learningRate"].(float64); ok {
			cfg.LearningRate = v
		}
		if v, ok := x.Parameters["loraRank"].(float64); ok {
			cfg.LoRARank = int(v)
		}
		if v, ok := x.Parameters["loraAlpha"].(float64); ok {
			cfg.LoRAAlpha = int(v)
		}
		if v, ok := x.Parameters["seed"].(float64); ok && v >= 0 {
			cfg.Seed = uint64(v)
		}
		if v, ok := x.Parameters["checkpointEvery"].(float64); ok {
			cfg.CheckpointEvery = int(v)
		}
		if v, ok := x.Parameters["earlyStoppingPatience"].(float64); ok {
			cfg.EarlyStoppingPatience = int(v)
		}
		if v, ok := x.Parameters["minValidationImprovement"].(float64); ok {
			cfg.MinValidationImprovement = v
		}
		if v, ok := x.Parameters["resumeFrom"].(string); ok {
			cfg.ResumeFrom = v
		}
		if v, ok := x.Parameters["weightDecay"].(float64); ok {
			cfg.WeightDecay = v
		}
		if v, ok := x.Parameters["maxGradientNorm"].(float64); ok {
			cfg.MaxGradientNorm = v
		}
		if v, ok := x.Parameters["maxSequenceLength"].(float64); ok {
			cfg.MaxSequenceLength = int(v)
		}
		if v, ok := x.Parameters["computeBackend"].(string); ok {
			cfg.ComputeBackend = strings.ToLower(strings.TrimSpace(v))
		}
		if values, ok := x.Parameters["targetModules"].([]any); ok {
			cfg.TargetModules = cfg.TargetModules[:0]
			for _, value := range values {
				if target, ok := value.(string); ok && strings.TrimSpace(target) != "" {
					cfg.TargetModules = append(cfg.TargetModules, strings.TrimSpace(target))
				}
			}
		}
		if values, ok := x.Parameters["gpuDevices"].([]any); ok {
			cfg.GPUDevices = cfg.GPUDevices[:0]
			for _, value := range values {
				if device, ok := value.(float64); ok && device >= 0 {
					cfg.GPUDevices = append(cfg.GPUDevices, int(device))
				}
			}
		}
		if values, ok := x.Parameters["workerEndpoints"].([]any); ok {
			cfg.WorkerEndpoints = cfg.WorkerEndpoints[:0]
			for _, value := range values {
				if endpoint, ok := value.(string); ok && strings.TrimSpace(endpoint) != "" {
					cfg.WorkerEndpoints = append(cfg.WorkerEndpoints, strings.TrimRight(strings.TrimSpace(endpoint), "/"))
				}
			}
		}
		directory := filepath.Join(filepath.Dir(s.UploadDir), "runs", j.ID)
		if e := s.Trainer.StartNative(r.Context(), j, cfg, directory); e != nil {
			errJSON(w, 400, "start native training: "+e.Error())
			return
		}
	} else if e := s.Trainer.Start(r.Context(), j, x.Command); e != nil {
		errJSON(w, 400, e.Error())
		return
	}
	write(w, 202, j)
}
func (s *Server) cancelJob(w http.ResponseWriter, r *http.Request) {
	p := strings.TrimSuffix(strings.TrimPrefix(r.URL.Path, "/api/v1/training/jobs/"), "/cancel")
	if !s.Trainer.Cancel(p) {
		errJSON(w, 404, "job is not running")
		return
	}
	write(w, 202, map[string]string{"status": "cancelling"})
}
