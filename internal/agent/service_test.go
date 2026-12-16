package agent

import (
	"context"
	"path/filepath"
	"testing"

	"github.com/sypra-labs/sypra-ai/internal/store"
	"github.com/sypra-labs/sypra-ai/internal/websearch"
)

func TestInternalFeaturesAreNotPublicTools(t *testing.T) {
	st, err := store.Open(filepath.Join(t.TempDir(), "state.json"))
	if err != nil {
		t.Fatal(err)
	}
	defer st.Close()
	service := New(st, websearch.New(), nil)
	catalog, err := service.Catalog(context.Background())
	if err != nil || len(catalog) != 0 {
		t.Fatalf("catalog=%#v err=%v", catalog, err)
	}
	workflow, err := service.WorkflowCatalog(context.Background(), "model-a", "project-a")
	if err != nil || len(workflow) != 2 {
		t.Fatalf("workflow=%#v err=%v", workflow, err)
	}
	run, err := service.Execute(context.Background(), "model-a", "project-a", "terminal.run", map[string]any{"command": "echo"}, false)
	if err != nil || run.Status != "awaiting_approval" {
		t.Fatalf("internal terminal feature should queue for approval: run=%#v err=%v", run, err)
	}
}
