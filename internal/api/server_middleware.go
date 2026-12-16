package api

import (
	"log/slog"
	"net/http"
	"runtime/debug"
	"time"

	"github.com/sypra-labs/sypra-ai/internal/observability"
)

func (s *Server) cors(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Access-Control-Allow-Origin", s.CORSOrigin)
		w.Header().Set("Access-Control-Allow-Headers", "Content-Type, Authorization")
		w.Header().Set("Access-Control-Allow-Methods", "GET, POST, PATCH, DELETE, OPTIONS")
		if r.Method == "OPTIONS" {
			w.WriteHeader(204)
			return
		}
		next.ServeHTTP(w, r)
	})
}
func (s *Server) log(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		start := time.Now()
		traceID := observability.TraceID(r)
		telemetryRequest := s.Telemetry.BeginHTTP(r)
		if telemetryRequest != nil {
			traceID = telemetryRequest.TraceID()
			w.Header().Set("traceparent", telemetryRequest.Traceparent())
		}
		w.Header().Set("X-Request-ID", traceID)
		response := &statusResponseWriter{ResponseWriter: w, status: http.StatusOK}
		next.ServeHTTP(response, r)
		duration := time.Since(start)
		if telemetryRequest != nil {
			telemetryRequest.End(response.status, duration)
		}
		if s.Metrics != nil {
			s.Metrics.Observe(r.Method, r.URL.Path, response.status, duration)
		}
		attributes := []any{"traceID", traceID, "method", r.Method, "path", r.URL.Path, "status", response.status, "bytes", response.bytes, "duration", duration}
		if response.status >= http.StatusInternalServerError {
			s.logger().Error("API request completed with server error", attributes...)
		} else if response.status >= http.StatusBadRequest {
			s.logger().Warn("API request completed with client error", attributes...)
		} else {
			s.logger().Info("API request completed", attributes...)
		}
	})
}
func (s *Server) recover(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		defer func() {
			if recovered := recover(); recovered != nil {
				s.logger().Error("unhandled API panic", "traceID", w.Header().Get("X-Request-ID"), "panic", recovered, "stack", string(debug.Stack()))
				errJSON(w, http.StatusInternalServerError, "internal server error")
			}
		}()
		next.ServeHTTP(w, r)
	})
}

type statusResponseWriter struct {
	http.ResponseWriter
	status int
	bytes  int
}

func (w *statusResponseWriter) WriteHeader(status int) {
	w.status = status
	w.ResponseWriter.WriteHeader(status)
}
func (w *statusResponseWriter) Write(data []byte) (int, error) {
	n, err := w.ResponseWriter.Write(data)
	w.bytes += n
	return n, err
}
func (s *Server) logger() *slog.Logger {
	if s.Logger != nil {
		return s.Logger
	}
	return slog.Default()
}
