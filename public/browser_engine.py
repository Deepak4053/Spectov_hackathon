"""JSON boundary between the browser worker and the Python engine."""
from json import dumps, loads
from neuroroute import benchmark, run_inference


async def run_request(payload, update, gemini):
    options = loads(payload)

    async def provider(prompt, timeout):
        return loads(await gemini(prompt, timeout))

    callback = (lambda state: update(dumps(state))) if update else None
    options["provider"] = provider if options.get("provider") else None
    result = await run_inference(**options, update=callback)
    return dumps({"run": result, "history": options.get("history")})


async def run_benchmark(payload, progress):
    options = loads(payload)
    return dumps(await benchmark(**options, progress=progress))
