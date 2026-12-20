import asyncio, json
from lightrag.operate import _process_extraction_result, _process_json_extraction_result, _rebuild_from_extraction_result
class KV:
    async def get_by_id(self, k): return {"file_path":"f"}
body = json.dumps({"entities":[{"name":"Alice","type":"person","description":"Alice is a pilot."}],
                   "relationships":[{"source":"Alice","target":"Acme","keywords":"work","description":"Alice flies for Acme."}]})
J = {
 "plain": body, "fence": "```json\n"+body+"\n```", "fence-unclosed": "```json\n"+body,
 "fence-unclosed-nl": "```json\n"+body+"\n", "bare-json-tag": "json\n"+body, "JSON-tag": "JSON\n"+body,
 "prose": "Here is the extraction result:\n"+body, "prose-fence": "Here is the JSON:\n```json\n"+body+"\n```",
 "bom": "﻿"+body, "trailing-prose": body+"\nLet me know!", "fence-trailing-prose": "```json\n"+body+"\n```\nDone.",
 "think-unclosed": "<think>reasoning"+body, "html-pre": "<pre>"+body+"</pre>",
 "truncated": body[:-30], "fence-truncated": "```json\n"+body[:-30],
}
T_rec = "entity<|#|>Alice<|#|>person<|#|>Alice is a pilot.\nrelation<|#|>Alice<|#|>Acme<|#|>work<|#|>Alice flies for Acme.\n<|COMPLETE|>"
T = {"plain": T_rec, "fence": "```\n"+T_rec+"\n```", "lead-brace-note": "{note: records follow}\n"+T_rec,
     "lead-bracket": "[Output]\n"+T_rec, "lead-json-label": "[\"entity\"]\n"+T_rec, "lead-paren": "(entity list)\n"+T_rec,
     "fence-json-label": "```json\n"+T_rec+"\n```"}
def cnt(r): n,e=r; return (len(n), len(e))
async def main():
    print("JSON mode: ingest vs rebuild (entities, relations)")
    for k,v in J.items():
        a=cnt(await _process_json_extraction_result(v,"c",1,"f")); b=cnt(await _rebuild_from_extraction_result(KV(),v,"c",1))
        print(f"  {k:22s} ingest={a} rebuild={b} {'DIFF' if a!=b else ''}")
    print("TEXT mode")
    for k,v in T.items():
        a=cnt(await _process_extraction_result(v,"c",1,"f")); b=cnt(await _rebuild_from_extraction_result(KV(),v,"c",1))
        print(f"  {k:22s} ingest={a} rebuild={b} {'DIFF' if a!=b else ''}")
asyncio.run(main())
