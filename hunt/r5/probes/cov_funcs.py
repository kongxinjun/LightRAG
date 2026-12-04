import ast, json, sys
cov = json.load(open(sys.argv[1]))
for path, data in cov["files"].items():
    if not any(k in path for k in sys.argv[2].split(",")):
        continue
    executed = set(data["executed_lines"]); missing = set(data["missing_lines"])
    tree = ast.parse(open(path).read())
    rows = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            lines = set(range(node.body[0].lineno, node.end_lineno + 1))
            stmt = lines & (executed | missing)
            if not stmt: continue
            hit = len(stmt & executed)
            rows.append((hit / len(stmt), len(stmt), node.name, node.lineno))
    print("==", path.split("lightrag-round5/")[1])
    for frac, n, name, ln in sorted(rows):
        if frac < 0.35 and n >= 8:
            print(f"   {frac:4.0%} of {n:4d}  {name}:{ln}")
