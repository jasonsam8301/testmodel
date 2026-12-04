def command(port):
    args = ["server"]
    if port:
        args.extend(["--port", str(port)])
    return args
