// Package praisonai provides an HTTP client for the PraisonAI Jobs API.
package praisonai

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"time"
)

// Client accesses the PraisonAI Jobs API. It can be shared by goroutines.
type Client struct {
	runsURL string
	apiKey  string
	http    *http.Client
}

// NewClient creates a client for an absolute server URL, including any proxy
// path prefix. A nil httpClient uses a 30-second HTTP request timeout.
func NewClient(baseURL, apiKey string, httpClient *http.Client) (*Client, error) {
	base, err := url.Parse(baseURL)
	if err != nil || (base.Scheme != "http" && base.Scheme != "https") ||
		base.Hostname() == "" || base.User != nil || base.ForceQuery ||
		base.RawQuery != "" || strings.Contains(baseURL, "#") {
		return nil, errors.New("PraisonAI base URL must be an absolute HTTP(S) URL without credentials, query, or fragment")
	}
	if httpClient == nil {
		httpClient = &http.Client{Timeout: 30 * time.Second}
	}
	return &Client{
		runsURL: strings.TrimRight(base.String(), "/") + "/api/v1/runs",
		apiKey:  apiKey,
		http:    httpClient,
	}, nil
}

// APIError describes a non-2xx HTTP response. Body contains up to 64 KiB of
// the response and may contain structured validation details or plain text.
type APIError struct {
	StatusCode int
	RetryAfter string
	Body       []byte
}

func (e *APIError) Error() string {
	return fmt.Sprintf("PraisonAI Jobs API returned HTTP %d", e.StatusCode)
}

// Submit starts a job. A nonempty headerKey takes precedence over the request's
// IdempotencyKey on the server.
func (c *Client) Submit(ctx context.Context, request SubmitRequest, headerKey string) (*SubmitResponse, error) {
	body, err := json.Marshal(request)
	if err != nil {
		return nil, fmt.Errorf("encode PraisonAI job submission: %w", err)
	}
	var result SubmitResponse
	headers, err := c.do(ctx, http.MethodPost, c.runsURL, body, headerKey, &result)
	if err != nil {
		return nil, err
	}
	result.Location = headers.Get("Location")
	result.RetryAfter = headers.Get("Retry-After")
	return &result, nil
}

// List returns one page of jobs matching the supplied filters.
func (c *Client) List(ctx context.Context, options ListOptions) (*ListResponse, error) {
	query := url.Values{}
	if options.Status != "" {
		query.Set("status", string(options.Status))
	}
	if options.SessionID != "" {
		query.Set("session_id", options.SessionID)
	}
	if options.Page != 0 {
		query.Set("page", strconv.Itoa(options.Page))
	}
	if options.PageSize != 0 {
		query.Set("page_size", strconv.Itoa(options.PageSize))
	}
	endpoint := c.runsURL
	if len(query) > 0 {
		endpoint += "?" + query.Encode()
	}
	return getResponse[ListResponse](ctx, c, http.MethodGet, endpoint)
}

// Status returns the job's current state and progress.
func (c *Client) Status(ctx context.Context, jobID string) (*StatusResponse, error) {
	return jobResponse[StatusResponse](ctx, c, http.MethodGet, jobID, "")
}

// Result returns a terminal job's result. A pending job produces HTTP 409.
func (c *Client) Result(ctx context.Context, jobID string) (*ResultResponse, error) {
	return jobResponse[ResultResponse](ctx, c, http.MethodGet, jobID, "/result")
}

// Cancel requests cancellation and returns the updated state.
func (c *Client) Cancel(ctx context.Context, jobID string) (*StatusResponse, error) {
	return jobResponse[StatusResponse](ctx, c, http.MethodPost, jobID, "/cancel")
}

func jobResponse[T any](ctx context.Context, c *Client, method, jobID, suffix string) (*T, error) {
	if jobID == "" || jobID == "." || jobID == ".." {
		return nil, errors.New("invalid PraisonAI job ID")
	}
	return getResponse[T](ctx, c, method, c.runsURL+"/"+url.PathEscape(jobID)+suffix)
}

func getResponse[T any](ctx context.Context, c *Client, method, endpoint string) (*T, error) {
	var result T
	if _, err := c.do(ctx, method, endpoint, nil, "", &result); err != nil {
		return nil, err
	}
	return &result, nil
}

func (c *Client) do(ctx context.Context, method, endpoint string, body []byte, headerKey string, result any) (http.Header, error) {
	req, err := http.NewRequestWithContext(ctx, method, endpoint, bytes.NewReader(body))
	if err != nil {
		return nil, fmt.Errorf("build PraisonAI request: %w", err)
	}
	req.Header.Set("Accept", "application/json")
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	if c.apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+c.apiKey)
	}
	if headerKey != "" {
		req.Header.Set("Idempotency-Key", headerKey)
	}

	response, err := c.http.Do(req)
	if err != nil {
		return nil, fmt.Errorf("send PraisonAI request: %w", err)
	}
	defer response.Body.Close()
	if response.StatusCode < 200 || response.StatusCode >= 300 {
		errorBody, readErr := io.ReadAll(io.LimitReader(response.Body, 64<<10))
		apiErr := &APIError{
			StatusCode: response.StatusCode,
			RetryAfter: response.Header.Get("Retry-After"),
			Body:       errorBody,
		}
		if readErr != nil {
			return nil, errors.Join(apiErr, fmt.Errorf("read PraisonAI error response: %w", readErr))
		}
		return nil, apiErr
	}
	if err := json.NewDecoder(response.Body).Decode(result); err != nil {
		return nil, fmt.Errorf("decode PraisonAI response: %w", err)
	}
	return response.Header, nil
}
