"""Library modules must not act at import: no sys.argv, file I/O, printing or loops at module level (only imports,
constants, definitions and an `if __name__ == '__main__':` block). Static check (AST), no imports executed."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IO_CALLS = {'open', 'print', 'read_text', 'read_bytes', 'write_text', 'write_bytes', 'load', 'dump', 'mkdir', 'glob'}


def violations():
    out = []
    for p in sorted((ROOT / 'fieldca').rglob('*.py')):
        src = p.read_text(encoding='utf8')
        for n in ast.parse(src).body:
            if isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant):
                continue
            if isinstance(n, ast.If) and '__main__' in ast.dump(n.test):
                continue
            seg = ast.get_source_segment(src, n) or ''
            calls = [c.func for c in ast.walk(n) if isinstance(c, ast.Call)]
            names = {getattr(f, 'attr', None) or getattr(f, 'id', None) for f in calls}
            if 'argv' in seg or names & IO_CALLS or isinstance(n, (ast.For, ast.While, ast.With, ast.Expr, ast.If, ast.Try)):
                out.append('%s:%d %s' % (p.relative_to(ROOT), n.lineno, seg.splitlines()[0][:90]))
    return out


def test_no_module_level_side_effects():
    v = violations()
    assert not v, '\n'.join(v)


if __name__ == '__main__':
    print('\n'.join(violations()) or 'none')
