import sys, zipfile, pickletools, collections
z = zipfile.ZipFile(sys.argv[1]); out = collections.Counter(); ops = collections.Counter()
pk = [n for n in z.namelist() if n.endswith(".pkl")]; print("pickles", pk, "entries", len(z.namelist()))
for n in pk:
    data = z.read(n); strs = []
    for op, arg, pos in pickletools.genops(data):
        ops[op.name] += 1
        if op.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "SHORT_BINSTRING", "BINSTRING", "STRING"): strs.append(arg)
        elif op.name == "GLOBAL": out[arg.replace(" ", ".")] += 1
        elif op.name == "STACK_GLOBAL": out[f"{strs[-2]}.{strs[-1]}"] += 1
        elif op.name == "INST": out["INST " + str(arg)] += 1
for g, c in sorted(out.items()): print(g, c)
print({k: ops[k] for k in ("REDUCE", "BUILD", "NEWOBJ", "OBJ", "INST", "EXT1", "EXT2", "EXT4") if ops[k]})
