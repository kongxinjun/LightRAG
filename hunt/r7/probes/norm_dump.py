import sys, json, random, inspect
from lightrag.utils import normalize_entity_name
rng = random.Random(int(sys.argv[1]))
pool = list("aAbBzZ 0129") + list("\"'“”‘’「」『』《》〈〉()（）[]【】{}<>·・•‧ㆍ-_.,;:!?/\\|*#&%$@~`^") + list("\t　 ​‍﻿") + list("가나다한국서울北京東京ÉéÅåßẞ") + ["́", "̈"]
names = set()
base = ["Alice", "O'Reilly", "AT&T", "C#", "Kim Jong", "김철수", "北京大学", "Café", "The \"Best\" Co", "Dr. Who", "U.S.A.", "Ünïcode Lab", "x·y", "ㆍ가나", "가·나", "《三体》", "“Alice”", "'Alice'", "\"Alice\"", "(Alice)", "Alice (CEO)", "Mr. Alice", "ALICE", "alice"]
for b in base:
    names.add(b)
    for _ in range(40):
        s = list(b)
        for _ in range(rng.randint(1, 3)):
            op = rng.random(); i = rng.randint(0, len(s))
            if op < 0.5: s.insert(i, rng.choice(pool))
            elif s: s[min(i, len(s)-1)] = rng.choice(pool)
        names.add("".join(s))
        c = rng.choice(['"', "'", "“", "「", "(", "《", "「", " "])
        cl = {'"': '"', "'": "'", "“": "”", "「": "」", "(": ")", "《": "》", " ": " "}[c]
        names.add(c + b + cl); names.add(c + c + b + cl + cl); names.add(c + b); names.add(b + cl)
for _ in range(4000):
    names.add("".join(rng.choice(pool) for _ in range(rng.randint(1, 8))))
out = {}
sig = inspect.signature(normalize_entity_name)
for n in sorted(names):
    try:
        out[n] = normalize_entity_name(n)
    except Exception as e:
        out[n] = "EXC:" + type(e).__name__
json.dump(out, open(sys.argv[2], "w"), ensure_ascii=False)
print(len(out), str(sig))
