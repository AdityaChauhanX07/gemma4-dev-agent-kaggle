def total_len(o):
    if hasattr(o, "__len__"):
        return len(o)
    return 0
