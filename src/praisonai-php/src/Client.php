<?php
declare(strict_types=1);

namespace PraisonAI\Jobs;

/** Synchronous client for the Jobs REST API. Responses are decoded associative arrays. */
final class Client
{
    private string $baseUrl;
    private ?\Closure $transport;

    /** @param null|callable(string,string,array,?string):array{int,string} $transport */
    public function __construct(string $baseUrl = 'http://127.0.0.1:8005', private readonly ?string $apiKey = null, ?callable $transport = null)
    {
        $this->baseUrl = rtrim($baseUrl, '/');
        $this->transport = $transport === null ? null : \Closure::fromCallable($transport);
    }

    /** @param array<string,mixed> $options Additional JobSubmitRequest fields. */
    public function submit(string $prompt, array $options = [], ?string $idempotencyKey = null): array
    {
        foreach (['config', 'recipe_config'] as $field) {
            if (isset($options[$field]) && $options[$field] === []) { $options[$field] = (object) []; }
        }
        return $this->request('POST', '/api/v1/runs', ['prompt' => $prompt] + $options, $idempotencyKey);
    }

    public function list(?string $status = null, ?string $sessionId = null, ?int $page = null, ?int $pageSize = null): array
    {
        $query = array_filter(['status' => $status, 'session_id' => $sessionId, 'page' => $page, 'page_size' => $pageSize], static fn ($value) => $value !== null);
        return $this->request('GET', '/api/v1/runs' . ($query ? '?' . http_build_query($query, '', '&', PHP_QUERY_RFC3986) : ''));
    }

    public function status(string $jobId): array { return $this->request('GET', $this->jobPath($jobId)); }
    public function result(string $jobId): array { return $this->request('GET', $this->jobPath($jobId) . '/result'); }
    public function cancel(string $jobId): array { return $this->request('POST', $this->jobPath($jobId) . '/cancel'); }

    private function jobPath(string $jobId): string { return '/api/v1/runs/' . rawurlencode($jobId); }

    private function request(string $method, string $path, ?array $body = null, ?string $idempotencyKey = null): array
    {
        $headers = ['Accept: application/json'];
        if ($this->apiKey !== null) { $headers[] = 'Authorization: Bearer ' . $this->apiKey; }
        if ($idempotencyKey !== null) { $headers[] = 'Idempotency-Key: ' . $idempotencyKey; }
        $payload = $body === null ? null : json_encode($body, JSON_THROW_ON_ERROR);
        if ($payload !== null) { $headers[] = 'Content-Type: application/json'; }
        [$status, $response] = $this->transport !== null
            ? ($this->transport)($method, $this->baseUrl . $path, $headers, $payload)
            : $this->send($method, $this->baseUrl . $path, $headers, $payload);
        if ($status < 200 || $status >= 300) { throw new ApiException($status, $response); }
        $decoded = json_decode($response, true, 512, JSON_THROW_ON_ERROR);
        if (!is_array($decoded)) { throw new \UnexpectedValueException('Jobs API response must be a JSON object or array'); }
        return $decoded;
    }

    /** @return array{int,string} */
    private function send(string $method, string $url, array $headers, ?string $payload): array
    {
        $curl = curl_init($url);
        curl_setopt_array($curl, [CURLOPT_CUSTOMREQUEST => $method, CURLOPT_HTTPHEADER => $headers, CURLOPT_RETURNTRANSFER => true, CURLOPT_CONNECTTIMEOUT => 10, CURLOPT_TIMEOUT => 60, CURLOPT_FOLLOWLOCATION => false]);
        if ($payload !== null) { curl_setopt($curl, CURLOPT_POSTFIELDS, $payload); }
        $response = curl_exec($curl);
        if ($response === false) {
            throw new \RuntimeException('Jobs API transport error: ' . curl_error($curl), curl_errno($curl));
        }
        return [curl_getinfo($curl, CURLINFO_RESPONSE_CODE), $response];
    }
}
