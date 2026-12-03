from .logger import DecisionLog

s = DecisionLog().summary()
print(f"Requests: {s['total']}  allowed: {s['allowed']}  blocked: {s['blocked']}")
print(f"Average time per request: {s['avg_ms']} ms\n")
print("Blocks by stage and guard:")
for stage, guard, n in s["blocks"]:
    print(f"  {stage:<7} {guard:<24} {n}")