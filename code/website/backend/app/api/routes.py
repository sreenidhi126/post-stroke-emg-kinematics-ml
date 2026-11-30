from typing import List, Optional

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from app.services import handlers

router = APIRouter(prefix="/api")


class AnalysisRequest(BaseModel):
    upload_id: str
    participant_id: str
    group_collection: str
    session: Optional[str] = None


def _wrap(fn, *args):
    try:
        return fn(*args)
    except handlers.ApiError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.message)


@router.get("/health")
def health():
    return handlers.health()


@router.get("/movements")
def movements():
    return handlers.movements()


@router.get("/methodology")
def methodology():
    return handlers.methodology()


@router.post("/upload")
async def upload(files: List[UploadFile] = File(...)):
    payload = [(f.filename or "unnamed", await f.read()) for f in files]
    return handlers.upload(payload)


@router.get("/upload/{upload_id}")
def get_validation(upload_id: str):
    return _wrap(handlers.get_validation, upload_id)


@router.post("/analysis")
def analysis(req: AnalysisRequest):
    return _wrap(handlers.analyse, req.upload_id, req.participant_id, req.group_collection, req.session)


@router.get("/report.csv", response_class=PlainTextResponse)
def report_csv(upload_id: str, participant_id: str, group_collection: str):
    return PlainTextResponse(_wrap(handlers.report_csv, upload_id, participant_id, group_collection),
                             media_type="text/csv")


@router.get("/research/summary")
def research_summary():
    return handlers.research_summary()


@router.get("/research/models")
def research_models():
    return _wrap(handlers.research_models)


@router.get("/research/stats/{scope}")
def research_stats(scope: str):
    return _wrap(handlers.research_stats, scope)


@router.get("/dataset")
def dataset():
    return handlers.dataset_info()


@router.get("/recording/timeseries")
def recording_timeseries(upload_id: str, participant_id: str, group_collection: str, task: int):
    return _wrap(handlers.timeseries, upload_id, participant_id, group_collection, task)


@router.get("/activity/{task}")
def activity(task: int, upload_id: str = None, participant_id: str = None, group_collection: str = None):
    return _wrap(handlers.activity, task, upload_id, participant_id, group_collection)


@router.get("/emg/view/{task}")
def emg_view(task: int, upload_id: str = None, participant_id: str = None, group_collection: str = None, session: str = None):
    return _wrap(handlers.emg_view, task, upload_id, participant_id, group_collection, session)


@router.get("/emg/preprocessing")
def emg_preprocessing(channel: int = 1):
    from app.services import emg_preprocessing as ep
    return ep.view(channel)


@router.get("/progress")
def progress(upload_id: str, participant_id: str, group_collection: str, baseline: str = None,
             followup: str = None, mode: str = "combined", emg_thr: float = None, kin_thr: float = None,
             combined_thr: float = None):
    thr = {k: v for k, v in (("emg", emg_thr), ("kin", kin_thr), ("combined", combined_thr)) if v is not None}
    return _wrap(handlers.progress, upload_id, participant_id, group_collection, baseline, followup, thr, mode)
