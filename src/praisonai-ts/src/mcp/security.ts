/**
 * MCP Security - Authentication, authorization, and rate limiting
 * 
 * Provides security policies for MCP servers.
 */

import { tokenMatches } from '../utils/bind-guard';
import { setHidden } from '../utils/hidden';
import { Logger } from '../utils/logger';
import { randomUUID } from '../utils/uuid';

/**
 * Security policy type
 */
export type SecurityPolicyType =
    | 'allow' | 'deny' | 'authenticate' | 'rate-limit'
    /** Your own check: give the policy a `validate` function */
    | 'authentication' | 'authorization' | 'ip-filter';

/** A policy that can be passed to `removePolicy(policy.id)` */
type CreatedPolicy = SecurityPolicy & { id: string };

/** What the policies know about a request */
export interface SecurityRequest {
    path?: string;
    method?: string;
    headers?: Record<string, string | string[] | undefined>;
    /** Address of the client */
    ip?: string;
    /** Who a rate limit counts; default: `ip` */
    clientId?: string;
}

/**
 * Authentication method
 */
export type AuthMethod = 'none' | 'api-key' | 'bearer' | 'basic' | 'oauth';

/**
 * Rate limit config
 */
export interface RateLimitConfig {
    /** Requests per window */
    requests: number;
    /** Window duration in ms */
    windowMs: number;
    /** Key function to identify client */
    keyFn?: (request: any) => string | undefined;
}

/**
 * Security policy
 */
export interface SecurityPolicy {
    /** Filled in when left out */
    id?: string;
    name: string;
    type: SecurityPolicyType;
    /** Paths/methods this applies to */
    match?: { path?: string; method?: string };
    /** Auth config */
    auth?: {
        method: AuthMethod;
        /** Header that holds the credentials (default: `Authorization`; for `api-key` also `X-API-Key`) */
        header?: string;
        validate?: (token: string) => Promise<boolean> | boolean;
    };
    /** Your own check. It decides alone, whatever the type of the policy is. */
    validate?: (request: SecurityRequest) => Promise<SecurityResult> | SecurityResult;
    /** Rate limit config */
    rateLimit?: RateLimitConfig;
    /** Priority (higher = first) */
    priority?: number;
}

/**
 * Security context
 */
export interface SecurityContext {
    authenticated: boolean;
    userId?: string;
    roles?: string[];
    permissions?: string[];
    metadata?: Record<string, any>;
}

/**
 * Security result
 */
export interface SecurityResult {
    allowed: boolean;
    reason?: string;
    /** HTTP status for a request that is not allowed */
    code?: number;
    context?: SecurityContext;
}

export interface MCPSecurityConfig {
    policies?: SecurityPolicy[];
    /**
     * Keys that callers may use. Every request needs one, unless a policy of the
     * type `authenticate` or `authentication` says who may call: `api-key` and
     * `bearer` policies without their own `validate` accept these keys. Empty texts
     * are no keys: a list with nothing else in it, or an empty one, refuses everyone.
     */
    apiKeys?: string[];
    logging?: boolean;
    /** Told about every request that a policy refuses */
    onViolation?: (policy: SecurityPolicy, request: SecurityRequest, result: SecurityResult) => void;
}

/** Expired rate limits are removed once there are this many. */
const MAX_IDLE_RATE_LIMITS = 1000;

const UNAUTHORIZED = 401;
const FORBIDDEN = 403;
const TOO_MANY_REQUESTS = 429;

/**
 * Rate limit state
 */
interface RateLimitState {
    count: number;
    windowStart: number;
}

/**
 * MCPSecurity - Security manager for MCP servers
 */
export class MCPSecurity {
    readonly id: string;
    private policies: SecurityPolicy[] = [];
    private apiKeys!: Set<string>;
    /** Stays when the last key is removed: that must not open the server. */
    private usesKeys: boolean;
    private readonly keyPolicy = createApiKeyPolicy('api-key');
    private rateLimits: Map<string, RateLimitState>;
    private logging: boolean;
    private onViolation: MCPSecurityConfig['onViolation'];

    constructor(config?: MCPSecurityConfig) {
        this.id = randomUUID();
        setHidden(this, { apiKeys: new Set((config?.apiKeys ?? []).filter(key => typeof key === 'string' && key.trim())) });
        this.usesKeys = Array.isArray(config?.apiKeys);
        this.onViolation = config?.onViolation;
        this.rateLimits = new Map();
        this.logging = config?.logging ?? false;
        for (const policy of config?.policies ?? []) this.addPolicy(policy);
        if (this.asksForKey && this.apiKeys.size === 0) {
            Logger.warnAlways('MCP security: `apiKeys` has no key in it, so every request is refused. Is the variable that holds the key set? Leave `apiKeys` out for a server without keys.');
        }
    }

    /**
     * Add API key
     */
    addApiKey(key: string): void {
        this.apiKeys.add(key);
        this.usesKeys = true;
    }

    /**
     * Remove API key
     */
    removeApiKey(key: string): boolean {
        return this.apiKeys.delete(key);
    }

    /**
     * Add security policy
     */
    addPolicy(policy: SecurityPolicy): void {
        policy.id ??= randomUUID();
        this.policies.push(policy);
        this.policies.sort((a, b) => (b.priority ?? 0) - (a.priority ?? 0));
    }

    /**
     * Remove policy
     */
    removePolicy(id: string): boolean {
        const index = this.policies.findIndex(p => p.id === id);
        if (index >= 0) {
            this.policies.splice(index, 1);
            return true;
        }
        return false;
    }

    /**
     * Check request against security policies
     */
    async check(request: SecurityRequest): Promise<SecurityResult> {
        // Find matching policies
        const matchingPolicies = this.policies.filter(p => this.matchPolicy(p, request));
        let authenticated = false;
        if (this.asksForKey) {
            // Before a stranger counts towards a rate limit; but after your own checks, which may know the caller.
            if (this.policies.some(policy => policy.validate)) matchingPolicies.push(this.keyPolicy);
            else matchingPolicies.unshift(this.keyPolicy);
        }

        for (const policy of matchingPolicies) {
            if (policy === this.keyPolicy && authenticated) continue;
            const result = await this.evaluatePolicy(policy, request);
            authenticated ||= result.context?.authenticated ?? false;
            if (!result.allowed) {
                result.code ??= FORBIDDEN;
                this.onViolation?.(policy, request, result);
                if (this.logging) {
                    console.error(`[MCPSecurity] Denied by policy ${policy.name}: ${result.reason}`);
                }
                return result;
            }
        }

        return { allowed: true, context: { authenticated } };
    }

    /** The same as `check()`. */
    validate(request: SecurityRequest): Promise<SecurityResult> {
        return this.check(request);
    }

    /** Whether there are keys and no policy that checks the caller, so that every request needs one of the keys */
    private get asksForKey(): boolean {
        return this.usesKeys && !this.policies.some(({ type }) => type === 'authenticate' || type === 'authentication');
    }

    /** Whether every request has to show credentials */
    get requiresAuthentication(): boolean {
        return this.asksForKey || this.policies.some(policy =>
            policy.type === 'authenticate' && !policy.match && !policy.validate);
    }

    /**
     * Validate API key
     */
    validateApiKey(key: string): boolean {
        return [...this.apiKeys].some(accepted => tokenMatches(key, accepted));
    }

    /**
     * Extract token from headers
     */
    extractToken(headers: Record<string, string>): string | null {
        const auth = headers['authorization'] ?? headers['Authorization'];
        if (!auth) return null;

        if (auth.startsWith('Bearer ')) {
            return auth.slice(7);
        }
        if (auth.startsWith('Basic ')) {
            return auth.slice(6);
        }
        return auth;
    }

    /**
     * Check rate limit
     */
    checkRateLimit(clientId: string, config: RateLimitConfig): boolean {
        const key = `${clientId}:${config.requests}:${config.windowMs}`;
        const now = Date.now();

        let state = this.rateLimits.get(key);
        if (!state && this.rateLimits.size >= MAX_IDLE_RATE_LIMITS) {
            for (const [other, { windowStart }] of this.rateLimits) {
                if (now - windowStart >= config.windowMs && other.endsWith(`:${config.windowMs}`)) this.rateLimits.delete(other);
            }
        }

        if (!state || now - state.windowStart >= config.windowMs) {
            state = { count: 0, windowStart: now };
        }

        state.count++;
        this.rateLimits.set(key, state);

        return state.count <= config.requests;
    }

    /**
     * Get rate limit remaining
     */
    getRateLimitRemaining(clientId: string, config: RateLimitConfig): number {
        const key = `${clientId}:${config.requests}:${config.windowMs}`;
        const state = this.rateLimits.get(key);
        if (!state) return config.requests;
        return Math.max(0, config.requests - state.count);
    }

    /**
     * Validate credentials for a given auth method (fail closed by default)
     */
    private async validateCredentials(
        auth: NonNullable<SecurityPolicy['auth']>,
        token: string
    ): Promise<boolean> {
        switch (auth.method) {
            case 'none':
                return true;

            case 'api-key':
            case 'bearer':
                if (auth.validate) {
                    return auth.validate(token);
                }
                if (this.apiKeys.size === 0) {
                    return false;
                }
                return this.validateApiKey(token);

            case 'basic':
            case 'oauth':
                if (!auth.validate) {
                    return false;
                }
                return auth.validate(token);

            default:
                return false;
        }
    }

    /**
     * Match policy against request
     */
    private matchPolicy(policy: SecurityPolicy, request: { path?: string; method?: string }): boolean {
        if (!policy.match) return true;

        if (policy.match.path && request.path) {
            if (!request.path.startsWith(policy.match.path)) return false;
        }

        if (policy.match.method && request.method) {
            if (request.method.toUpperCase() !== policy.match.method.toUpperCase()) return false;
        }

        return true;
    }

    /**
     * Evaluate policy
     */
    private async evaluatePolicy(
        policy: SecurityPolicy,
        request: SecurityRequest
    ): Promise<SecurityResult> {
        if (policy.validate) return { ...(await policy.validate(request)) };
        switch (policy.type) {
            case 'deny':
                return { allowed: false, reason: 'Denied by policy' };

            case 'allow':
                return { allowed: true };

            case 'authenticate':
                if (!policy.auth) {
                    return { allowed: false, reason: 'Authentication policy misconfigured' };
                }

                const token = this.readCredentials(policy.auth, request.headers ?? {});
                if (!token?.trim()) {
                    return { allowed: false, reason: 'Authentication required', code: UNAUTHORIZED };
                }

                const valid = await this.validateCredentials(policy.auth, token);
                if (!valid) {
                    return { allowed: false, reason: 'Invalid credentials', code: UNAUTHORIZED };
                }

                return { allowed: true, context: { authenticated: true } };

            case 'rate-limit':
                if (!policy.rateLimit) return { allowed: true };

                const clientId = policy.rateLimit.keyFn?.(request) ?? request.clientId ?? request.ip ?? 'anonymous';
                if (!this.checkRateLimit(clientId, policy.rateLimit)) {
                    return { allowed: false, reason: 'Rate limit exceeded', code: TOO_MANY_REQUESTS };
                }

                return { allowed: true };

            default:
                return { allowed: false, reason: `Policy '${policy.name}' (${policy.type}) has no validate function` };
        }
    }

    private readCredentials(auth: NonNullable<SecurityPolicy['auth']>, headers: NonNullable<SecurityRequest['headers']>): string | null {
        const read = (name: string): string => {
            const key = Object.keys(headers).find(header => header.toLowerCase() === name.toLowerCase());
            const value = key === undefined ? undefined : headers[key];
            return (Array.isArray(value) ? value[0] : value) ?? '';
        };
        const names = auth.header ? [auth.header] : auth.method === 'api-key' ? ['x-api-key', 'authorization'] : ['authorization'];
        const value = names.map(read).find(Boolean);
        return value === undefined ? null : this.extractToken({ authorization: value });
    }

    /**
     * Clear rate limits
     */
    clearRateLimits(): void {
        this.rateLimits.clear();
    }

    /**
     * Get stats
     */
    getStats(): { policyCount: number; apiKeyCount: number; rateLimitEntries: number } {
        return {
            policyCount: this.policies.length,
            apiKeyCount: this.apiKeys.size,
            rateLimitEntries: this.rateLimits.size,
        };
    }
}

/**
 * Create security instance
 */
export function createMCPSecurity(config?: MCPSecurityConfig): MCPSecurity {
    return new MCPSecurity(config);
}

export interface ApiKeyPolicyOptions {
    /** Accepted keys. With none, every request is refused. */
    keys: string[];
    /** Header that holds the key (default: `X-API-Key`, or `Authorization: Bearer <key>`) */
    header?: string;
    name?: string;
}

/**
 * Create API key authentication policy, from a list of keys or from a name and
 * your own check. With a name alone, the `apiKeys` of `MCPSecurity` are accepted.
 */
export function createApiKeyPolicy(options: ApiKeyPolicyOptions): CreatedPolicy;
export function createApiKeyPolicy(name: string, validate?: (key: string) => Promise<boolean> | boolean): CreatedPolicy;
export function createApiKeyPolicy(
    options: string | ApiKeyPolicyOptions,
    validate?: (key: string) => Promise<boolean> | boolean,
): CreatedPolicy {
    const { name = 'api-key', keys, header } = typeof options === 'string' ? { name: options } as Partial<ApiKeyPolicyOptions> : options;
    return {
        id: randomUUID(),
        name,
        type: 'authenticate',
        auth: {
            method: 'api-key',
            header,
            // In a function, so that the keys do not show up where the policy is printed.
            validate: typeof options === 'string' ? validate : key => (keys ?? []).some(accepted => tokenMatches(key, accepted)),
        },
        priority: 100,
    };
}

export interface RateLimitPolicyOptions {
    /** Requests per window */
    requests: number;
    /** Window duration in ms */
    window: number;
    /** Who is counted (default: the client's address) */
    keyExtractor?: (request: SecurityRequest) => string | undefined;
    name?: string;
}

/**
 * Create rate limit policy
 */
export function createRateLimitPolicy(options: RateLimitPolicyOptions): CreatedPolicy;
export function createRateLimitPolicy(name: string, requests: number, windowMs: number): CreatedPolicy;
export function createRateLimitPolicy(options: string | RateLimitPolicyOptions, requests?: number, windowMs?: number): CreatedPolicy {
    const limit: RateLimitConfig = typeof options === 'string'
        ? { requests: requests!, windowMs: windowMs! }
        : { requests: options.requests, windowMs: options.window, keyFn: options.keyExtractor };
    return {
        id: randomUUID(),
        name: typeof options === 'string' ? options : options.name ?? 'rate-limit',
        type: 'rate-limit',
        rateLimit: limit,
        priority: 50,
    };
}

// Default export
export default MCPSecurity;
