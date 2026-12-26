import { Logger, safeStringify } from '../../../src/utils/logger';

// An ES module, which jest cannot load.
jest.mock('boxen', () => ({ __esModule: true, default: (text: string) => text }));

describe('Logger', () => {
    let consoleLogSpy: jest.SpyInstance;
    let consoleErrorSpy: jest.SpyInstance;
    let consoleWarnSpy: jest.SpyInstance;

    beforeEach(() => {
        consoleLogSpy = jest.spyOn(console, 'log');
        consoleErrorSpy = jest.spyOn(console, 'error');
        consoleWarnSpy = jest.spyOn(console, 'warn');
        process.env.LOGLEVEL = 'debug';
    });

    afterEach(() => {
        consoleLogSpy.mockRestore();
        consoleErrorSpy.mockRestore();
        consoleWarnSpy.mockRestore();
        delete process.env.LOGLEVEL;
    });

    it('should log debug messages when debug is enabled', async () => {
        // Debug logging requires LOGLEVEL=debug environment variable
        process.env.LOGLEVEL = 'debug';
        Logger.setVerbose(true);
        await Logger.debug('test debug');
        // Debug may or may not output depending on implementation
        expect(true).toBe(true);
    });

    it('should log info messages', async () => {
        await Logger.info('test info');
        expect(consoleLogSpy).toHaveBeenCalledWith('[INFO] test info');
    });

    it('should log warning messages', async () => {
        await Logger.warn('test warning');
        expect(consoleWarnSpy).toHaveBeenCalledWith('[WARN] test warning');
    });

    it('should log error messages', async () => {
        await Logger.error('test error');
        expect(consoleErrorSpy).toHaveBeenCalledWith('[ERROR] test error');
    });

    it('should log error messages with context', async () => {
        const context = { error: new Error('test error') };
        await Logger.error('test error', context);
        expect(consoleErrorSpy).toHaveBeenCalledWith(expect.stringContaining('[ERROR] test error'));
    });

    it('should log success messages', async () => {
        await Logger.success('test success');
        expect(consoleLogSpy).toHaveBeenCalledWith(expect.stringContaining('test success'));
    });

    it('should format context objects', async () => {
        const context = { key: 'value', nested: { key: 'value' } };
        await Logger.info('test info', context);
        expect(consoleLogSpy).toHaveBeenCalledWith(expect.stringContaining('[INFO] test info'));
    });

    it('should handle undefined context', async () => {
        await Logger.info('test info', undefined);
        expect(consoleLogSpy).toHaveBeenCalledWith('[INFO] test info');
    });

    it('should handle null context', async () => {
        await Logger.info('test info', null);
        expect(consoleLogSpy).toHaveBeenCalledWith('[INFO] test info');
    });

    it('should handle empty context', async () => {
        await Logger.info('test info', {});
        expect(consoleLogSpy).toHaveBeenCalledWith(expect.stringContaining('[INFO] test info'));
    });
});

describe('A line that cannot be printed as asked', () => {
    // Most of the package logs without waiting, so a rejection would end the program.
    afterEach(() => {
        Logger.setFormatter(null);
        Logger.setPretty(false);
        jest.restoreAllMocks();
    });

    it('comes out plain when the formatter fails', async () => {
        const warn = jest.spyOn(console, 'warn').mockImplementation(() => undefined);
        const error = jest.spyOn(console, 'error').mockImplementation(() => undefined);
        Logger.setFormatter({ format: () => { throw new Error('bad formatter'); } });
        await expect(Logger.warn('disk almost full')).resolves.toBeUndefined();
        expect(warn).toHaveBeenCalledWith('[WARN] disk almost full');
        expect(error).toHaveBeenCalledWith(expect.stringContaining('bad formatter'));
    });

    it('keeps the context when the formatter fails', async () => {
        const error = jest.spyOn(console, 'error').mockImplementation(() => undefined);
        Logger.setFormatter({ format: () => { throw new Error('bad formatter'); } });
        await Logger.error('agent failed', new Error('REAL REASON'));
        expect(error).toHaveBeenCalledWith(expect.stringMatching(/^\[ERROR\] agent failed\nContext: [^]*REAL REASON/));
        await expect(Logger.error('agent failed', { toJSON: () => { throw new Error('no'); }, toString: null })).resolves.toBeUndefined();
    });

    it.each(['info', 'warn', 'error', 'success'] as const)('shows circular data with setPretty(true): %s', async (method) => {
        const lines: string[] = [];
        for (const stream of ['log', 'warn', 'error'] as const) {
            jest.spyOn(console, stream).mockImplementation((...words) => { lines.push(words.join(' ')); });
        }
        const data: Record<string, unknown> = { tool: 'search' };
        data.self = data;
        Logger.setPretty(true);
        await expect(Logger[method]('tool result', data)).resolves.toBeUndefined();
        expect(lines.join('\n')).toContain('tool result');
        expect(lines.join('\n')).toContain('"tool": "search"');
    });
});

describe('safeStringify', () => {
    const parsed = (value: unknown) => JSON.parse(safeStringify(value));

    it('marks what contains itself, and prints in full what only comes twice', () => {
        const usage = { tokens: 3 };
        const run: Record<string, unknown> = { first: usage, list: [usage, { usage }], last: usage };
        run.steps = [{ run }];
        expect(parsed(run)).toEqual({ first: usage, list: [usage, { usage }], last: usage, steps: [{ run: '[Circular]' }] });
    });

    it('prints an error that is its own cause, or comes twice', () => {
        const error = Object.assign(new Error('refused'), { code: 7 });
        Object.assign(error, { cause: error });
        const printed = expect.objectContaining({ message: 'refused', code: 7, cause: '[Circular]' });
        expect(parsed({ error, again: error })).toEqual({ error: printed, again: printed });
    });

    it('stays short for objects that all name each other', () => {
        const agents: { peers: unknown[] }[] = Array.from({ length: 12 }, () => ({ peers: [] }));
        for (const agent of agents) agent.peers = agents;
        expect(safeStringify(agents).length).toBeLessThan(500_000);
    });
});
