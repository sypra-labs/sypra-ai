package api

import (
	"archive/zip"
	"encoding/json"
	"net/http"
	"time"
)

func (s *Server) metrics(w http.ResponseWriter, r *http.Request) {
	v, e := s.Store.Summary(r.Context())
	respond(w, v, e)
}
func (s *Server) diagnosticBundle(w http.ResponseWriter, r *http.Request) {
	summary, err := s.Store.Summary(r.Context())
	if err != nil {
		s.logger().Error("build diagnostic summary", "error", err)
		errJSON(w, http.StatusInternalServerError, "unable to build diagnostic bundle")
		return
	}
	jobs, err := s.Store.Jobs(r.Context())
	if err != nil {
		s.logger().Error("build diagnostic jobs", "error", err)
		errJSON(w, http.StatusInternalServerError, "unable to build diagnostic bundle")
		return
	}
	type jobStatus struct {
		ID, Status, Phase string
		Progress          float64
		CreatedAt         time.Time
	}
	safeJobs := make([]jobStatus, 0, len(jobs))
	for _, job := range jobs {
		safeJobs = append(safeJobs, jobStatus{ID: job.ID, Status: job.Status, Phase: job.Phase, Progress: job.Progress, CreatedAt: job.CreatedAt})
	}
	w.Header().Set("Content-Type", "application/zip")
	w.Header().Set("Content-Disposition", `attachment; filename="sypra-diagnostics.zip"`)
	archive := zip.NewWriter(w)
	defer archive.Close()
	writeEntry := func(name string, value any) {
		entry, createErr := archive.Create(name)
		if createErr == nil {
			_ = json.NewEncoder(entry).Encode(value)
		}
	}
	writeEntry("manifest.json", map[string]any{"createdAt": time.Now().UTC(), "redacted": true, "schema": 1})
	writeEntry("usage-summary.json", summary)
	writeEntry("training-status.json", safeJobs)
	if s.Runners != nil {
		writeEntry("runner-status.json", s.Runners.Statuses())
	}
}
func (s *Server) clientLog(w http.ResponseWriter, r *http.Request) {
	var entry struct {
		Level, Event, At, Method, URL, StatusText, Error string
		Status, DurationMs                               int
	}
	if !decode(w, r, &entry) {
		return
	}
	s.logger().Error("UI client diagnostic", "level", entry.Level, "event", entry.Event, "at", entry.At, "method", entry.Method, "url", entry.URL, "status", entry.Status, "statusText", entry.StatusText, "durationMs", entry.DurationMs, "error", entry.Error)
	w.WriteHeader(http.StatusNoContent)
}
