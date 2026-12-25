import { LLMError } from '../../../errors-base';
import { kindOf } from '../../model-error';

/**
 * Error codes for AI SDK errors
 */
export type AISDKErrorCode =
  | 'PROVIDER_ERROR'      // Provider-specific error
  | 'RATE_LIMIT'          // 429 - Too many requests
  | 'AUTHENTICATION'      // 401/403 - Auth failure
  | 'INVALID_REQUEST'     // 400 - Bad request
  | 'MODEL_NOT_FOUND'     // Model doesn't exist
  | 'PROVIDER_NOT_FOUND'  // Provider not registered
  | 'TIMEOUT'             // Request timeout
  | 'NETWORK'             // Network failure
  | 'CANCELLED'           // Request cancelled
  | 'MISSING_DEPENDENCY'  // AI SDK not installed
  | 'UNKNOWN';            // Unknown error

/**
 * Custom error class for AI SDK errors
 */
export class AISDKError extends LLMError {
  public readonly code: AISDKErrorCode;
  /** The same as `status`. */
  public readonly statusCode?: number;

  constructor(
    message: string,
    code: AISDKErrorCode,
    isRetryable: boolean,
    cause?: unknown,
    statusCode?: number
  ) {
    super(message, { isRetryable, cause, status: statusCode, errorCategory: kindOf({ status: statusCode, message, cause }).category });
    this.name = 'AISDKError';
    this.code = code;
    this.statusCode = statusCode;
  }

  toString(): string {
    return `${this.name}: ${this.message}`;
  }
}
