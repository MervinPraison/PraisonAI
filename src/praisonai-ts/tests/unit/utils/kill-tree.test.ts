import { killTree } from '../../../src/utils/kill-tree';

describe('killTree', () => {
  const child = () => ({ pid: 4321, kill: jest.fn() });
  afterEach(() => jest.restoreAllMocks());

  it('ends what a program started on Windows too, where child.kill() ends only the program', () => {
    const program = child();
    const on = jest.fn();
    const spawn = jest.fn(() => ({ on }));
    const kill = jest.spyOn(process, 'kill').mockReturnValue(true);
    killTree(program as any, spawn as any, 'SIGTERM', 'win32');
    expect(spawn).toHaveBeenCalledWith('taskkill', ['/pid', '4321', '/t', '/f'], expect.objectContaining({ stdio: 'ignore' }));
    expect(kill).not.toHaveBeenCalled();
    expect(program.kill).not.toHaveBeenCalled();
    // Without taskkill, at least the program itself.
    on.mock.calls.find(([event]) => event === 'error')![1](new Error('spawn taskkill ENOENT'));
    expect(program.kill).toHaveBeenCalled();
  });

  it('signals the whole group elsewhere, and the program alone when there is no group', () => {
    const program = child();
    const kill = jest.spyOn(process, 'kill').mockReturnValueOnce(true).mockImplementationOnce(() => { throw new Error('ESRCH'); });
    killTree(program as any, jest.fn() as any, 'SIGTERM', 'linux');
    expect(kill).toHaveBeenCalledWith(-4321, 'SIGTERM');
    expect(program.kill).not.toHaveBeenCalled();
    killTree(program as any, jest.fn() as any, 'SIGTERM', 'linux');
    expect(program.kill).toHaveBeenCalledWith('SIGTERM');
  });
});
