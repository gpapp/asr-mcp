import asyncio
import asr_mcp.core.model_state as ms


def test_run_model_lane_serializes_and_sets_owner():
    ms.executor = __import__("concurrent.futures").futures.ThreadPoolExecutor(max_workers=2)
    ms.state.model_lock = asyncio.Lock()
    ms.state.model_lane_owner = None
    events = []

    def work(name):
        events.append(("start", name, ms.state.model_lane_owner))
        import time; time.sleep(0.05)
        events.append(("end", name, ms.state.model_lane_owner))

    async def main():
        await asyncio.gather(
            ms.run_model_lane("a", work, "a"),
            ms.run_model_lane("b", work, "b"),
        )

    asyncio.run(main())
    assert events[0][2] in ("a", "b")
    assert not (events[0][0] == "start" and events[1][0] == "start" and events[0][1] != events[1][1])
    assert ms.state.model_lane_owner is None
    ms.executor.shutdown(wait=False)


def test_diarizer_has_run_sync():
    from asr_mcp.diarization.pipeline import Diarizer
    assert callable(getattr(Diarizer, "run_sync", None))


def test_diarizer_run_sync_is_not_async():
    import inspect
    from asr_mcp.diarization.pipeline import Diarizer
    assert not inspect.iscoroutinefunction(Diarizer.run_sync)


def test_voiceprint_router_imports_lane_helpers():
    src = open("asr_mcp/api/voiceprint_router.py").read()
    assert "run_model_lane" in src or "model_lane" in src
