import json, os
s = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "job.txt")).read().split()
print("mode=" + s[0]); print("m=" + json.dumps(list(range(20)) if s[0] == "full" else s[1:]))
