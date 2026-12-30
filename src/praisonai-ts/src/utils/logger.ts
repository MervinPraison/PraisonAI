import { openAsyncStore, type AsyncStore } from '../agent/run-scope';

export enum LogLevel {
    DEBUG = 0,
    INFO = 1,
    WARN = 2,
    ERROR = 3
}

// ============================================================================
// Structured logging support
// Python parity: praisonaiagents/_logging.py (StructuredFormatter,
// configure_structured_logging, get_logger). Python's `logging` module has
// named loggers, formatters and records; here the same three concepts are
// layered onto the existing static `Logger` instead of a second log system.
// ============================================================================

/**
 * Python `logging` level names as they appear in `record.levelname`, so a
 * structured record filtered by `level` matches Python output ("WARNING",
 * not "WARN").
 */
export type LogLevelName = 'DEBUG' | 'INFO' | 'WARNING' | 'ERROR';

const LEVEL_NAMES: Record<LogLevel, LogLevelName> = {
    [LogLevel.DEBUG]: 'DEBUG',
    [LogLevel.INFO]: 'INFO',
    [LogLevel.WARN]: 'WARNING',
    [LogLevel.ERROR]: 'ERROR',
};

/** Prefix used by the plain (non-structured, non-pretty) console output. */
const LEVEL_TAGS: Record<LogLevel, string> = {
    [LogLevel.DEBUG]: 'DEBUG',
    [LogLevel.INFO]: 'INFO',
    [LogLevel.WARN]: 'WARN',
    [LogLevel.ERROR]: 'ERROR',
};

/** Root logger name; every {@link getLogger} name is prefixed with it, as in Python. */
export const ROOT_LOGGER_NAME = 'praisonaiagents';

/**
 * One log event, the counterpart of Python's `logging.LogRecord`. Field
 * comments give the Python attribute each one mirrors.
 */
export interface LogRecord {
    /** Logger name (`record.name`). */
    name: string;
    /** Level name (`record.levelname`). */
    level: LogLevelName;
    /** Rendered message (`record.getMessage()`). */
    message: string;
    /** Event time (`record.created`); defaults to now. */
    timestamp?: Date;
    /** Source module name without extension (`record.module`). */
    module?: string;
    /** Calling function name (`record.funcName`). */
    function?: string;
    /** Source line number (`record.lineno`). */
    line?: number;
    /** Attached exception (`record.exc_info`). */
    error?: unknown;
    /** Attached stack text (`record.stack_info`). */
    stackInfo?: string;
    /** Free-form context passed to the `Logger` methods (no Python counterpart). */
    context?: unknown;
    /** Per-logger structured fields (`record.extra_data`, from `get_logger(extra_data=...)`). */
    extraData?: Record<string, unknown> | null;
}

/** Anything that can turn a {@link LogRecord} into a line of output (Python `logging.Formatter`). */
export interface LogFormatter {
    format(record: LogRecord): string;
}

/** Of objects that come more than once, so many are printed again: a net of objects has a huge number of paths. */
const MAX_REPEATED = 1000;

function circularReplacer() {
    const seen = new WeakSet();
    let repeated = 0;
    /** The objects around the current value, outermost first, and what is printed for each. */
    const around: { value: object; printed: object }[] = [];
    return function (this: unknown, _key: string, value: any) {
        if (typeof value !== 'object' || value === null) return value;
        // `this` is the printed object that holds the value: those after it are complete.
        while (around.length > 0 && around[around.length - 1].printed !== this) around.pop();
        if (seen.has(value)) {
            if (around.some((outer) => outer.value === value)) return '[Circular]';
            if (++repeated > MAX_REPEATED) return '[Repeated]';
        }
        seen.add(value);
        let printed = value;
        // JSON.stringify(new Error('x')) is '{}': name, message and stack are not enumerable.
        if (value instanceof Error) {
            const { name, message, stack } = value;
            printed = { ...value, name, message, stack };
        }
        around.push({ value, printed });
        return printed;
    };
}

/** JSON of anything: circular data and errors as well. Never throws. @internal */
export function safeStringify(value: unknown, indent?: number): string {
    try {
        return JSON.stringify(value, circularReplacer(), indent);
    } catch {
        try {
            return String(value);
        } catch {
            return '[cannot be printed]'; // no `toString`, or one that throws
        }
    }
}

/**
 * Minimal `strftime` covering the directives Python's default log formats use
 * (`%Y %m %d %H %M %S %f %X %x %%`). Unknown directives are left as written.
 */
function strftime(date: Date, format: string): string {
    const pad = (n: number, width = 2) => String(n).padStart(width, '0');
    return format.replace(/%([a-zA-Z%])/g, (whole, directive: string) => {
        switch (directive) {
            case 'Y': return String(date.getFullYear());
            case 'm': return pad(date.getMonth() + 1);
            case 'd': return pad(date.getDate());
            case 'H': return pad(date.getHours());
            case 'M': return pad(date.getMinutes());
            case 'S': return pad(date.getSeconds());
            case 'f': return pad(date.getMilliseconds() * 1000, 6);
            case 'X': return `${pad(date.getHours())}:${pad(date.getMinutes())}:${pad(date.getSeconds())}`;
            case 'x': return `${pad(date.getMonth() + 1)}/${pad(date.getDate())}/${pad(date.getFullYear() % 100)}`;
            case '%': return '%';
            default: return whole;
        }
    });
}

/** The functions between {@link captureCallSite} and the code that logs. */
const LOGGER_FUNCTION_RE = /^(?:.+\.)?(?:captureCallSite|getLogger|log|debug|info|warn|warnAlways|warning|error)(?: \[as .+\])?$/;
const STACK_FRAME_RE = /^at (?:(.+?) \()?(.+?):(\d+):(\d+)\)?$/;

/**
 * Locate the first stack frame outside the logger, the way Python fills
 * `record.module` / `funcName` / `lineno` from the caller's frame. The logger is
 * known by its functions: the ESM build puts this code in one file with others. Only used
 * when a formatter is installed, so plain logging pays nothing for it.
 */
function captureCallSite(): Pick<LogRecord, 'module' | 'function' | 'line'> | undefined {
    const stack = new Error().stack;
    if (!stack) {
        return undefined;
    }
    let loggerFile: string | undefined;
    for (const raw of stack.split('\n').slice(1)) {
        const frame = raw.trim();
        const match = STACK_FRAME_RE.exec(frame);
        if (!match) {
            continue;
        }
        const [, fn, file, lineNo] = match;
        loggerFile ??= file;
        if ((file === loggerFile && LOGGER_FUNCTION_RE.test(fn ?? '')) || file.startsWith('node:') || file === '<anonymous>') {
            continue;
        }
        const base = file.split(/[\\/]/).pop() ?? file;
        const functionName = !fn || fn === 'Object.<anonymous>' ? '<module>' : fn;
        return { module: base.replace(/\.[^.]+$/, ''), function: functionName, line: Number(lineNo) };
    }
    return undefined;
}

/** Constructor options for {@link StructuredFormatter}. */
export interface StructuredFormatterOptions {
    /**
     * `strftime`-style format for the `timestamp` field (Python
     * `logging.Formatter(datefmt=...)`). `null` emits ISO 8601 (`toISOString`).
     */
    datefmt?: string | null;
}

/**
 * JSON formatter for structured logging in production environments.
 *
 * Python parity: `StructuredFormatter` in praisonaiagents/_logging.py. Emits
 * one JSON object per record with the same field names: `timestamp`, `level`,
 * `logger`, `message`, `module`, `function`, `line`, plus `exc_info` and
 * `stack_info` when present, then any `extraData` keys that do not collide
 * with those standard fields.
 */
export class StructuredFormatter implements LogFormatter {
    /** Field names that `extraData` may never overwrite (Python `_STANDARD_FIELDS`). */
    static readonly STANDARD_FIELDS: ReadonlySet<string> = new Set([
        'timestamp', 'level', 'logger', 'message',
        'module', 'function', 'line', 'exc_info', 'stack_info',
    ]);

    readonly datefmt: string | null;

    constructor(options: StructuredFormatterOptions = {}) {
        this.datefmt = options.datefmt ?? null;
    }

    /** Python `Formatter.formatTime`. */
    formatTime(record: LogRecord, datefmt: string | null = this.datefmt): string {
        const date = record.timestamp ?? new Date();
        return datefmt ? strftime(date, datefmt) : date.toISOString();
    }

    /** Python `Formatter.formatException`: the stack trace text of an error. */
    formatException(error: unknown): string {
        if (error instanceof Error) {
            return error.stack ?? `${error.name}: ${error.message}`;
        }
        return String(error);
    }

    /** Python `Formatter.formatStack`. */
    formatStack(stackInfo: string): string {
        return stackInfo;
    }

    /** Format a record as one line of JSON. Python `StructuredFormatter.format`. */
    format(record: LogRecord): string {
        const logData: Record<string, unknown> = {
            timestamp: this.formatTime(record, this.datefmt),
            level: record.level,
            logger: record.name,
            message: record.message,
            module: record.module ?? null,
            function: record.function ?? null,
            line: record.line ?? null,
        };

        // Include exception info if present
        if (record.error !== undefined && record.error !== null) {
            logData.exc_info = this.formatException(record.error);
        }
        if (record.stackInfo) {
            logData.stack_info = this.formatStack(record.stackInfo);
        }

        // Free-form Logger context travels under its own key so it can never
        // shadow a standard field or an extraData field.
        if (record.context !== undefined && record.context !== null) {
            logData.context = record.context;
        }

        // Merge extra fields without overwriting standard log fields
        if (record.extraData) {
            for (const [key, value] of Object.entries(record.extraData)) {
                if (!StructuredFormatter.STANDARD_FIELDS.has(key)) {
                    logData[key] = value;
                }
            }
        }

        return safeStringify(logData);
    }
}

/**
 * What an agent run lets through: every line, warnings and errors only (they go
 * to stderr), or errors only.
 */
export type RunLogs = 'all' | 'warnings' | 'none';

/** What a debug call that prints nothing returns. A turn makes several. */
const NOTHING = Promise.resolve();

/** Loaded by the first line that is printed with colours. */
const prettyLogger = async () => (await import('./pretty-logger')).PrettyLogger;

export class Logger {
    private static _level?: LogLevel;
    private static verbose: boolean = true;
    private static pretty: boolean = false;
    private static formatter: LogFormatter | null = null;
    /** Every line goes to stderr: stdout is for the JSON of a command. @internal */
    static offStdout = false;
    /** Agent runs in progress (see {@link Logger.duringRun}). */
    private static runs: Record<RunLogs, number> = { all: 0, warnings: 0, none: 0 };
    /** What the runs let through that `runVerbosity` does not know about, and how many there are. */
    private static unmarked: { logs: RunLogs; count: number } = { logs: 'all', count: 0 };
    /** What is let through while no run is in progress. */
    private static outsideRuns: RunLogs = 'all';
    /** What the run this code belongs to lets through. */
    private static runVerbosity: AsyncStore<RunLogs> | null | undefined;
    private static openingStore?: Promise<void>;

    private static get level(): LogLevel {
        if (this._level === undefined) {
            const logLevel = typeof process !== 'undefined' && process.env
                ? process.env.LOGLEVEL
                : undefined;
            this._level = logLevel === 'debug' ? LogLevel.DEBUG : LogLevel.INFO;
        }
        return this._level;
    }

    /** The lowest level that is printed, in place of the environment variable `LOGLEVEL`. */
    static setLevel(level: 'debug' | 'info' | 'warn' | 'error'): void {
        this._level = LogLevel[level.toUpperCase() as keyof typeof LogLevel] ?? this.level;
    }

    static setVerbose(verbose: boolean): void {
        this.verbose = verbose;
        if (verbose) this.outsideRuns = 'all';
    }

    /** An agent was made. A quiet one says nothing outside its runs either, but what other agents print in theirs is not its business. @internal */
    static agentMade(verbose: boolean): void {
        if (verbose) this.setVerbose(true);
        else this.outsideRuns = 'none';
    }

    /**
     * Run one agent turn, printing what its agent asked for (`true`: all, `false`: errors only).
     * `setVerbose` cannot do that: it is shared, and an agent made later may
     * have turned output back on.
     *
     * An async store slows every `await` of the process, so a run is marked
     * with one only while runs of different kinds overlap. The run that starts
     * second is the one marked, so unmarked runs are always all of one kind.
     * @internal
     */
    static async duringRun<T>(output: boolean | RunLogs, run: () => Promise<T>): Promise<T> {
        const logs: RunLogs = output === true ? 'all' : output === false ? 'none' : output;
        const inherited = this.runVerbosity?.getStore();
        const others = this.runs.all + this.runs.warnings + this.runs.none - this.runs[logs];
        let marked = others > 0 || (inherited !== undefined && inherited !== logs);
        if (marked) {
            if (this.runVerbosity === undefined) await (this.openingStore ??= openAsyncStore<RunLogs>().then((store) => { this.runVerbosity = store; }));
            marked = this.runVerbosity !== null;
        }
        this.runs[logs]++;
        if (!marked) this.unmarked = { logs, count: this.unmarked.count + 1 };
        try {
            return await (marked ? this.runVerbosity!.run(logs, run) : run());
        } finally {
            this.runs[logs]--;
            if (!marked) this.unmarked = { logs: this.unmarked.logs, count: this.unmarked.count - 1 };
        }
    }

    /** `logs`, but without the answers of models. Who reads debug lines still sees them. @internal */
    static withoutAnswers(logs: RunLogs): RunLogs {
        return logs === 'all' && this.level > LogLevel.DEBUG ? 'warnings' : logs;
    }

    /** Ask a model something that is not for the reader. @internal */
    static quietly<T>(run: () => Promise<T>): Promise<T> {
        const now = this.allowed;
        const logs = this.withoutAnswers(now);
        return logs === now ? run() : this.duringRun(logs, run);
    }

    private static get allowed(): RunLogs {
        if (!this.verbose) return 'none';
        // Without an async store (Node 18) overlapping runs cannot be told apart: print rather than lose a warning.
        if (this.runVerbosity === null) return this.runs.all > 0 ? 'all' : this.runs.warnings > 0 ? 'warnings' : this.runs.none > 0 ? 'none' : this.outsideRuns;
        return this.runVerbosity?.getStore() ?? (this.unmarked.count > 0 ? this.unmarked.logs : this.outsideRuns);
    }

    /** Whether lines that are no warning, which go to stdout, are left out. @internal */
    static get silent(): boolean {
        return this.allowed !== 'all';
    }

    /** `--verbose` of the command line. @internal */
    static showDetails = false;

    /** Whether a line comes with all details: at debug level, or for a formatter, which has a field for them. @internal */
    static get detailed(): boolean {
        return this.showDetails || this.level === LogLevel.DEBUG || this.formatter !== null;
    }

    static setPretty(pretty: boolean): void {
        this.pretty = pretty;
    }

    /**
     * Install (or with `null`, remove) a formatter. While one is installed,
     * every record from `Logger` and every {@link PraisonLogger} is rendered by
     * it instead of the plain/pretty output — the counterpart of Python's
     * `handler.setFormatter(...)` on the root handler.
     */
    static setFormatter(formatter: LogFormatter | null): void {
        this.formatter = formatter;
    }

    static getFormatter(): LogFormatter | null {
        return this.formatter;
    }

    /**
     * Route one event through the level/verbose gates and then to the
     * formatter, the pretty logger or the plain console. `name` and
     * `extraData` come from a named {@link PraisonLogger}.
     */
    static async log(
        level: LogLevel,
        message: string,
        context?: any,
        name?: string,
        extraData?: Record<string, unknown> | null,
        always = false
    ): Promise<void> {
        if (level < this.level) {
            return;
        }
        // Errors always print; everything else honours setVerbose(false).
        if (level < LogLevel.ERROR && !always && (level === LogLevel.WARN ? this.allowed === 'none' : this.silent)) {
            return;
        }

        const labelled = name ? `[${name}] ${message}` : message;
        const plain = () => this.write(
            level,
            `[${LEVEL_TAGS[level]}] ${labelled}${context ? '\nContext: ' + safeStringify(context, 2) : ''}`
        );
        // Most callers do not wait for a line, and a rejection that nobody handles ends the program.
        try {
            if (this.formatter) {
                const callSite = captureCallSite();
                const errorFromContext =
                    context && typeof context === 'object' && (context as any).error instanceof Error
                        ? (context as any).error
                        : undefined;
                const record: LogRecord = {
                    name: name ?? ROOT_LOGGER_NAME,
                    level: LEVEL_NAMES[level],
                    message,
                    timestamp: new Date(),
                    ...callSite,
                    error: errorFromContext,
                    context: context === undefined ? undefined : context,
                    extraData: extraData ?? undefined,
                };
                this.write(level, this.formatter.format(record));
                return;
            }

            if (this.pretty) {
                if (level === LogLevel.WARN) {
                    await (await prettyLogger()).warning(labelled, context);
                } else if (level === LogLevel.ERROR) {
                    await (await prettyLogger()).error(labelled, context);
                } else {
                    await (await prettyLogger()).info(labelled, context);
                }
                return;
            }

            plain();
        } catch (error) {
            plain();
            console.error(`[ERROR] The line above could not be printed as asked: ${(error as Error)?.message ?? error}`);
        }
    }

    private static write(level: LogLevel, line: string): void {
        if (level === LogLevel.ERROR) {
            console.error(line);
        } else if (level === LogLevel.WARN) {
            console.warn(line);
        } else if (this.offStdout) {
            console.error(line);
        } else {
            console.log(line);
        }
    }

    /** Whether debug lines are printed: a line that is not costs nothing when nobody makes it. @internal */
    static get debugging(): boolean {
        return this.level === LogLevel.DEBUG;
    }

    static debug(message: string, context?: any): Promise<void> {
        return LogLevel.DEBUG < this.level ? NOTHING : this.log(LogLevel.DEBUG, message, context);
    }

    static async info(message: string, context?: any): Promise<void> {
        await this.log(LogLevel.INFO, message, context);
    }

    static async warn(message: string, context?: any): Promise<void> {
        await this.log(LogLevel.WARN, message, context);
    }

    /** A warning about something lost, which `verbose: false` does not hide (Python: `logger.warning`). */
    static async warnAlways(message: string, context?: any): Promise<void> {
        await this.log(LogLevel.WARN, message, context, undefined, undefined, true);
    }

    static async error(message: string, context?: any): Promise<void> {
        await this.log(LogLevel.ERROR, message, context);
    }

    static async success(message: string, data?: unknown): Promise<void> {
        if (this.silent) return;

        if (this.pretty) {
            await (await prettyLogger()).success(message, data);
        } else {
            console.log(`✓ ${message}`);
            if (data) {
                console.log(data);
            }
        }
    }

    static async startSpinner(text: string): Promise<void> {
        if (this.silent) return;

        if (this.pretty) {
            await (await prettyLogger()).startSpinner(text);
        } else {
            console.log(`⟳ ${text}`);
        }
    }

    static async updateSpinner(text: string): Promise<void> {
        if (this.silent) return;

        if (this.pretty) {
            await (await prettyLogger()).updateSpinner(text);
        } else {
            console.log(`⟳ ${text}`);
        }
    }

    /** Not `silent`: a spinner started before a mute must still stop. @internal */
    static get mayHaveSpinner(): boolean {
        return this.verbose && this.pretty;
    }

    static async stopSpinner(success: boolean = true): Promise<void> {
        if (this.mayHaveSpinner) {
            await (await prettyLogger()).stopSpinner(success);
        } else {
            // Already logged in startSpinner
        }
    }

    static async table(headers: string[], data: (string | number)[][]): Promise<void> {
        if (this.silent) return;

        if (this.pretty) {
            await (await prettyLogger()).table(headers, data);
        } else {
            console.log(headers.join('\t'));
            data.forEach(row => console.log(row.join('\t')));
        }
    }

    static async section(title: string, content: string): Promise<void> {
        if (this.silent) return;

        if (this.pretty) {
            await (await prettyLogger()).section(title, content);
        } else {
            console.log(`\n=== ${title} ===`);
            console.log(content);
            console.log('='.repeat(title.length + 8));
        }
    }
}

// ============================================================================
// Named loggers
// ============================================================================

/**
 * A named logger sharing the static `Logger`'s level, verbosity and
 * formatter — Python's `logging.Logger` (or `_ExtraDataAdapter` when
 * `extraData` is set). Obtain one through {@link getLogger}.
 */
export class PraisonLogger {
    readonly name: string;
    readonly extraData: Record<string, unknown> | null;

    constructor(name: string, extraData: Record<string, unknown> | null = null) {
        this.name = name;
        this.extraData = extraData;
    }

    /** A logger with the same name and additional structured fields (Python `LoggerAdapter`). */
    withExtraData(extraData: Record<string, unknown>): PraisonLogger {
        return new PraisonLogger(this.name, { ...(this.extraData ?? {}), ...extraData });
    }

    debug(message: string, context?: any): Promise<void> {
        return Logger.log(LogLevel.DEBUG, message, context, this.name, this.extraData);
    }

    info(message: string, context?: any): Promise<void> {
        return Logger.log(LogLevel.INFO, message, context, this.name, this.extraData);
    }

    warn(message: string, context?: any): Promise<void> {
        return Logger.log(LogLevel.WARN, message, context, this.name, this.extraData);
    }

    /** Python spelling of {@link warn}. */
    warning(message: string, context?: any): Promise<void> {
        return this.warn(message, context);
    }

    error(message: string, context?: any): Promise<void> {
        return Logger.log(LogLevel.ERROR, message, context, this.name, this.extraData);
    }
}

const loggerRegistry = new Map<string, PraisonLogger>();

/**
 * Apply Python `get_logger`'s naming convention: every name lives under
 * `praisonaiagents.`; `__main__` becomes `praisonaiagents.main`; a
 * `praisonai`/`praisonai.x` name is re-rooted to `praisonaiagents.x`.
 */
export function normalizeLoggerName(name: string): string {
    if (name.startsWith(`${ROOT_LOGGER_NAME}.`)) {
        return name;
    }
    if (name === '__main__') {
        return `${ROOT_LOGGER_NAME}.main`;
    }
    if (name === 'praisonai' || name.startsWith('praisonai.')) {
        return ROOT_LOGGER_NAME + name.slice('praisonai'.length);
    }
    return `${ROOT_LOGGER_NAME}.${name}`;
}

/** Keyword options of {@link getLogger}; Python's keyword-only parameters. */
export interface GetLoggerOptions {
    /** Extra fields merged into every record from this logger (Python `extra_data`). */
    extraData?: Record<string, unknown> | null;
}

/**
 * Get a logger with consistent naming for PraisonAI modules.
 *
 * Python parity: `get_logger(name=None, *, extra_data=None)` in
 * praisonaiagents/_logging.py. The same name always returns the same instance
 * (Python's `logging.getLogger` registry); when `extraData` is given a fresh
 * adapter-style logger bound to that name is returned, as Python wraps the
 * base logger in `_ExtraDataAdapter`. With no name, the calling file's
 * basename stands in for Python's `__name__`.
 *
 * @example
 * const logger = getLogger('agent.heartbeat');           // praisonaiagents.agent.heartbeat
 * const scoped = getLogger('agent', { extraData: { agentId: 'assistant' } });
 */
export function getLogger(name: string | null = null, options: GetLoggerOptions = {}): PraisonLogger {
    const { extraData = null } = options;

    // Auto-detect the caller's module when no name is given.
    const resolvedName = normalizeLoggerName(name ?? captureCallSite()?.module ?? 'unknown');

    let base = loggerRegistry.get(resolvedName);
    if (!base) {
        base = new PraisonLogger(resolvedName);
        loggerRegistry.set(resolvedName, base);
    }

    // Wrap with an adapter-style logger when extra structured data is requested.
    if (extraData && Object.keys(extraData).length > 0) {
        return new PraisonLogger(resolvedName, extraData);
    }

    return base;
}

/**
 * Configure structured JSON logging for production environments.
 *
 * Python parity: `configure_structured_logging()` in praisonaiagents/_logging.py.
 * Exactly like Python it only acts when `PRAISONAI_STRUCTURED_LOGS=true`;
 * it then installs a {@link StructuredFormatter} on the `Logger`, which every
 * named logger shares. Useful for log aggregation (ELK, Splunk, CloudWatch).
 *
 * @example
 * process.env.PRAISONAI_STRUCTURED_LOGS = 'true';
 * configureStructuredLogging();
 */
export function configureStructuredLogging(): void {
    const flag = typeof process !== 'undefined' && process.env
        ? process.env.PRAISONAI_STRUCTURED_LOGS
        : undefined;
    if ((flag ?? '').toLowerCase() === 'true') {
        Logger.setFormatter(new StructuredFormatter());
    }
}
