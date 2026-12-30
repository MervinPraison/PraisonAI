/**
 * Python code tools: execute_code, analyze_code, format_code and lint_code.
 * Same names and results as Python (`tools/python_tools.py`).
 *
 * execute_code runs in a hosted Vercel Sandbox when its credentials are set.
 * Otherwise it runs in `python3` on this computer, as the Python SDK does: a
 * separate process without the environment variables of this one, with limits on
 * memory, files and time, and with only harmless builtins. That keeps mistakes
 * small; it is not a wall against hostile code, so every run asks for approval.
 */
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { tool } from '../decorator';
import { hasSandboxCredentials, runInSandbox } from '../builtins/code-execution';
import { pythonProgram } from '../../utils/python-program';
import { alsoOnPlace } from './on-place';
import { runProcess } from './run-process';
import { Workspace, fields } from './workspace';

const MAX_TIMEOUT_S = 30;

const PROGRAM = String.raw`
import ast, io, json, sys

request = json.load(sys.stdin)
code = request["code"]
action = request["action"]


def execute():
    try:
        import resource
        limits = (("RLIMIT_AS", 512 << 20), ("RLIMIT_CPU", int(request["timeout"]) + 1),
                  ("RLIMIT_FSIZE", 0), ("RLIMIT_NOFILE", 16), ("RLIMIT_NPROC", 0))
        for name, value in limits:
            try:
                resource.setrlimit(getattr(resource, name), (value, value))
            except (AttributeError, ValueError, OSError):
                pass
    except ImportError:
        pass  # Windows: only the time limit of the caller applies.

    def refuse(what):
        return {"result": None, "stdout": "", "stderr": "Not allowed here: " + what, "success": False}

    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError) as error:
        return {"result": None, "stdout": "", "stderr": "Syntax error: %s" % error, "success": False}

    allowed_dunders = {"__init__", "__name__", "__main__", "__str__", "__repr__", "__len__", "__eq__", "__lt__",
                       "__iter__", "__next__", "__enter__", "__exit__", "__add__", "__call__", "__hash__", "__doc__"}
    prefixes = ("f_", "gi_", "cr_", "ag_", "tb_", "co_")
    calls = {"exec", "eval", "compile", "open", "input", "breakpoint", "setattr", "delattr", "dir", "vars"}

    def hidden(name):
        return (name.startswith("__") and name not in allowed_dunders) or name.startswith(prefixes) \
            or name in ("format", "format_map")

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return refuse("import")
        if isinstance(node, ast.Attribute) and hidden(node.attr):
            return refuse("." + node.attr)
        if isinstance(node, ast.Name) and (node.id in calls or (node.id.startswith("__") and node.id not in allowed_dunders)):
            return refuse(node.id)
        if type(node).__name__ == "MatchClass" and any(hidden(name) for name in node.kwd_attrs):
            return refuse("this pattern")
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and "__" in node.value:
            if any(part not in allowed_dunders for part in __import__("re").findall(r"__\w+?__", node.value)):
                return refuse("text with a special name")

    def safe_getattr(obj, name, *default):
        if type(name) is not str or name.startswith("_") or hidden(name):
            raise AttributeError("This attribute is not allowed here")
        return getattr(obj, name, *default)

    import builtins
    names = """print len range enumerate zip map filter sum min max abs round sorted reversed any all int float str bool
        list tuple dict set frozenset bytes complex pow divmod isinstance issubclass type hasattr iter next repr chr ord bin hex oct
        slice property staticmethod classmethod super object Exception ValueError TypeError KeyError IndexError RuntimeError
        AttributeError StopIteration ZeroDivisionError OverflowError ArithmeticError LookupError AssertionError
        NotImplementedError RecursionError MemoryError __build_class__""".split()
    safe = {name: getattr(builtins, name) for name in names}
    safe["getattr"] = safe_getattr
    scope = {"__builtins__": safe, "__name__": "__main__"}

    out, err, real = io.StringIO(), io.StringIO(), (sys.stdout, sys.stderr)
    result, success = None, True
    # The last line is run once, as an expression, so its value can be returned.
    last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
    sys.stdout, sys.stderr = out, err
    try:
        exec(compile(tree, "<code>", "exec"), scope)
        if last is not None:
            value = eval(compile(ast.Expression(last.value), "<code>", "eval"), scope)
            result = None if value is None else str(value)
    except BaseException as error:
        success = False
        err.write("%s: %s" % (type(error).__name__, error))
    finally:
        sys.stdout, sys.stderr = real

    def cut(text):
        most = request["max_output_size"]
        if text is None or len(text) <= most:
            return text
        tail = min(most // 5, 500)
        return text[:most - tail] + "\n... [%d characters, cut] ...\n" % len(text) + text[-tail:]

    return {"result": cut(result), "stdout": cut(out.getvalue()), "stderr": cut(err.getvalue()), "success": success}


def analyze():
    tree = ast.parse(code)
    found = {"imports": [], "functions": [], "classes": [], "variables": [],
             "complexity": {"lines": len(code.splitlines()), "functions": 0, "classes": 0, "branches": 0}}
    size = found["complexity"]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found["imports"] += [name.name for name in node.names]
        elif isinstance(node, ast.ImportFrom):
            found["imports"] += ["%s.%s" % (node.module or "", name.name) for name in node.names]
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            found["functions"].append({"name": node.name, "args": [arg.arg for arg in node.args.args],
                                       "decorators": [ast.unparse(d) for d in node.decorator_list]})
            size["functions"] += 1
        elif isinstance(node, ast.ClassDef):
            found["classes"].append({"name": node.name, "bases": [ast.unparse(base) for base in node.bases],
                                     "decorators": [ast.unparse(d) for d in node.decorator_list]})
            size["classes"] += 1
        elif isinstance(node, ast.Assign):
            found["variables"] += [target.id for target in node.targets if isinstance(target, ast.Name)]
        elif isinstance(node, (ast.If, ast.While, ast.For)):
            size["branches"] += 1
    return found


def needs(package):
    from importlib import util
    if util.find_spec(package) is None:
        raise RuntimeError("The Python package %s is not installed. Install it with: pip install %s" % (package, package))


def format_code():
    if request["style"] == "black":
        needs("black")
        import black
        return black.format_str(code, mode=black.FileMode(line_length=request["line_length"]))
    needs("autopep8")
    import autopep8
    return autopep8.fix_code(code, options={"max_line_length": request["line_length"]})


def lint():
    needs("pylint")
    from pylint.lint.run import Run
    from pylint.reporters import JSONReporter
    with open("code_to_check.py", "w", encoding="utf-8") as file:
        file.write(code)
    reporter = JSONReporter(io.StringIO())
    Run(["code_to_check.py"], reporter=reporter, exit=False)
    results = {"errors": [], "warnings": [], "conventions": []}
    for message in reporter.messages:
        kind = {"error": "errors", "fatal": "errors", "warning": "warnings"}.get(message.category, "conventions")
        results[kind].append({"line": message.line, "column": message.column, "symbol": message.symbol,
                              "message": message.msg, "message-id": message.msg_id})
    return results


try:
    answer = {"ok": {"execute": execute, "analyze": analyze, "format": format_code, "lint": lint}[action]()}
except Exception as error:
    answer = {"error": str(error) or type(error).__name__}
print(json.dumps(answer))
`;

/** What PROGRAM answered. */
function answerIn(stdout: string, stderr = ''): unknown {
  let answer: { ok?: unknown; error?: string };
  try {
    answer = JSON.parse(stdout);
  } catch {
    throw new Error(`Python stopped without an answer${stderr ? `: ${stderr.trim().slice(-500)}` : ' (it may have used too much memory)'}`);
  }
  if (answer.error !== undefined) throw new Error(answer.error);
  return answer.ok;
}

interface CodeArgs { code: string; timeout?: number; max_output_size?: number }

const executing = ({ code, timeout = MAX_TIMEOUT_S, max_output_size = 10_000 }: CodeArgs) => ({
  action: 'execute', code, timeout: Math.min(MAX_TIMEOUT_S, timeout > 0 ? timeout : MAX_TIMEOUT_S), max_output_size: Math.min(200_000, Math.max(200, max_output_size)),
});
const stoppedAfter = (seconds: number) => ({ result: null, stdout: '', stderr: `Stopped after ${seconds} seconds`, success: false });

export function pythonTools() {
  const python = pythonProgram();

  /** Run one action of PROGRAM in an empty folder. Resolves to undefined when it ran out of time. */
  const run = async (request: { action: string; code: string; [key: string]: unknown }, seconds: number, signal?: AbortSignal) => {
    const cwd = fs.mkdtempSync(path.join(os.tmpdir(), 'praisonai-python-'));
    try {
      // -I: nothing the user installed or set can change how the restricted code runs.
      const args = [...(request.action === 'execute' ? ['-I'] : []), '-c', PROGRAM];
      const { stdout, stderr, stopped } = await runProcess(python, args, {
        cwd, timeoutMs: seconds * 1000, signal, input: JSON.stringify(request), maxOutput: 5_000_000,
      });
      if (stopped === 'cancelled') signal?.throwIfAborted();
      return stopped ? undefined : answerIn(stdout, stderr);
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === 'ENOENT') throw new Error(`Python 3 is needed for this tool, and "${python}" was not found`);
      throw error;
    } finally {
      fs.rmSync(cwd, { recursive: true, force: true });
    }
  };
  const inTime = async (request: Parameters<typeof run>[0], signal?: AbortSignal) => {
    const answer = await run(request, 60, signal);
    if (answer === undefined) throw new Error('Python did not finish within 60 seconds');
    return answer;
  };

  const code: [string, string] = ['string', 'Python code'];
  const look = { category: 'code', restartSafe: true } as const;
  return {
    execute_code: alsoOnPlace(new Workspace(), tool({
      name: 'execute_code',
      category: 'code',
      approval: 'critical',
      description: hasSandboxCredentials()
        ? 'Run Python code in a hosted sandbox and return what it prints. Use print() to see a value.'
        : 'Run Python code for calculations and return the value of its last line and what it prints. Imports, files and network are not available.',
      parameters: fields({
        code,
        'timeout?': ['number', `Seconds before it is stopped. Default and most: ${MAX_TIMEOUT_S}`],
        'max_output_size?': ['integer', 'Characters of output to return. Default: 10000'],
      }),
      execute: async (args: CodeArgs, context) => {
        const request = executing(args);
        const { timeout } = request;
        if (hasSandboxCredentials()) return runInSandbox(args.code, { timeoutMs: timeout * 1000, signal: context?.signal });
        return await run(request, timeout, context?.signal) ?? stoppedAfter(timeout);
      },
    }), async (place, args: CodeArgs) => {
      const request = executing(args);
      const answer = await place.python(PROGRAM, JSON.stringify(request), request.timeout);
      return { ...(answer === undefined ? stoppedAfter(request.timeout) : answerIn(answer) as object), ran_on: place.placeName };
    }),

    analyze_code: tool({
      ...look,
      name: 'analyze_code',
      description: 'List the imports, functions, classes and variables of Python code, without running it.',
      parameters: fields({ code }),
      execute: ({ code }: { code: string }, context) => inTime({ action: 'analyze', code }, context?.signal),
    }),

    format_code: tool({
      ...look,
      name: 'format_code',
      description: 'Format Python code.',
      parameters: fields({
        code,
        'style?': ['string', 'Default: black', { enum: ['black', 'pep8'] }],
        'line_length?': ['integer', 'Default: 88'],
      }),
      execute: ({ code, style = 'black', line_length = 88 }: { code: string; style?: string; line_length?: number }, context) =>
        inTime({ action: 'format', code, style, line_length }, context?.signal),
    }),

    lint_code: tool({
      ...look,
      name: 'lint_code',
      description: 'Check Python code for problems with pylint, without running it.',
      parameters: fields({ code }),
      execute: ({ code }: { code: string }, context) => inTime({ action: 'lint', code }, context?.signal),
    }),
  };
}
