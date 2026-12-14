<?php
declare(strict_types=1);

namespace PraisonAI\Jobs;

final class ApiException extends \RuntimeException
{
    public function __construct(public readonly int $statusCode, public readonly string $responseBody)
    {
        parent::__construct("Jobs API returned HTTP {$statusCode}: {$responseBody}", $statusCode);
    }
}
