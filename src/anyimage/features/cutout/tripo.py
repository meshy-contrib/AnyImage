"""Generate a textured Cutout mesh with the Tripo API."""

from dataclasses import dataclass
from math import pi
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import bpy
from blendjob import HTTPError

from ...common.conversion import activate_conversion_result
from ...common.image import image_base_name
from ...common.image_target import push_edit_undo
from ...runtime import require_online_access, runtime
from .generated_model import import_generated_model, save_generation_selection


@dataclass(frozen=True)
class TripoModel:
    label: str
    version: str
    enum_value: int
    credits: int
    supports_smart_low_poly: bool = False


SMART_LOW_POLY_CREDITS = 10
TRIPO_MODELS = {
    "TRIPO_H31": TripoModel("Tripo H3.1", "v3.1-20260211", enum_value=-2, credits=30, supports_smart_low_poly=True),
    "TRIPO_H35": TripoModel("Tripo H3.5", "v3.5-20261108", enum_value=-3, credits=40),
}
TRIPO_MODEL_ITEMS = tuple(
    (key, model.label, "Generate textured models from Cutout selections using the paid Tripo API", model.enum_value)
    for key, model in TRIPO_MODELS.items()
)


def tripo_options(settings, model):
    """Capture the selected model and its supported options before queuing."""
    return dict(
        model=model, pbr=settings.cutout_tripo_pbr, delight=settings.cutout_tripo_delight,
        smart_low_poly=TRIPO_MODELS[model].supports_smart_low_poly and settings.cutout_tripo_smart_low_poly,
    )


def tripo_error(response, key):
    """Explain HTTP, API and task failures without exposing credentials or HTML."""
    status = None
    if isinstance(response, HTTPError):
        status = response.status
        try:
            response = response.json()
        except ValueError:
            response = {"message": response.body.decode("utf-8", errors="replace")}
    if not isinstance(response, dict):
        response = {}

    code = response.get("error_code") or response.get("code")
    translate = bpy.app.translations.pgettext_iface
    if status == 401 or code in (2, 1002):
        return translate("Tripo authentication failed. Check the API key in Any Image preferences under Cutout")
    if code == 2010:
        return translate("Insufficient Tripo credits. Top up your Tripo account")
    if code == 2000:
        return translate("Tripo concurrency limit reached. Wait for a task to finish")
    if status == 429 or code == 1007:
        return translate("Too many Tripo requests. Try again later")
    message = str(response.get("error_message") or response.get("message") or "").strip()
    if not message or message.startswith("<"):
        message = str(response.get("status") or "")
    label = f"Tripo HTTP {status}" if status else "Tripo"
    if isinstance(code, int) and code:
        label += f" ({code})"
    message = message.replace(key, "***")[:500]
    return f"{label}: {message}" if message else label


def tripo_request(method, path, key, **options):
    try:
        response = yield from runtime.request(
            method, f"https://openapi.tripo3d.ai/v3/{path}",
            headers={"Authorization": f"Bearer {key}"}, timeout=120, **options,
        )
    except HTTPError as error:
        raise RuntimeError(tripo_error(error, key)) from error
    if response["code"] != 0:
        raise RuntimeError(tripo_error(response, key))
    return response["data"]


def download_tripo_model(task_id, key, destination):
    """Poll an existing task and download its signed URL without credentials."""
    deadline = monotonic() + 1200
    while monotonic() < deadline:
        yield from runtime.sleep(2)
        task = yield from tripo_request("GET", f"tasks/{task_id}", key)
        if task["status"] == "success":
            yield 0.85, "Downloading Tripo model"
            return (yield from runtime.request(
                "GET", task["output"]["model_url"], output=destination, timeout=600,
            ))
        if task["status"] not in {"queued", "running"}:
            raise RuntimeError(tripo_error(task, key))
        yield 0.1 + 0.007 * (task.get("progress") or 0), "Generating Tripo model"
    raise TimeoutError("Timed out waiting for the model")


def generate_tripo_model(target, source, path, *, key, model, pbr, delight, smart_low_poly):
    """Submit one paid task and place its textured mesh at the bound selection."""
    require_online_access()
    target.require_collection()
    if not hasattr(bpy.types, "IMPORT_SCENE_OT_gltf"):
        raise RuntimeError("Enable the Blender glTF 2.0 importer before using Tripo")
    name, uid = source.name, source.session_uid
    image_name = image_base_name(source.data)
    spec = TRIPO_MODELS[model]
    with TemporaryDirectory(prefix="anyimage-tripo-") as folder:
        image = Path(folder) / "selection.png"
        bounds = save_generation_selection(source, path, target, image)
        yield 0.05, "Uploading selection to Tripo"
        upload = yield from tripo_request("POST", "files", key, files={"file": image})
        yield 0.1, "Generating Tripo model"
        task = yield from tripo_request("POST", "generation/image-to-model", key, json={
            "input": upload["file_token"], "model": spec.version,
            "geometry_quality": "standard", "face_limit": 20000, "orientation": "align_image",
            "smart_low_poly": smart_low_poly, "quad": False,
            "texture": True, "pbr": pbr, "delight": delight,
            "texture_quality": "standard", "texture_version": "v3.5-20260815",
        })
        task_id = task["task_id"]
        print(f"[Any Image] Tripo task {task_id}", flush=True)
        try:
            glb = yield from download_tripo_model(task_id, key, Path(folder) / "model.glb")
            yield 0.95, "Importing Tripo model"
            # Tripo faces +X after glTF import.
            obj = import_generated_model(
                target, glb, bounds, name, image_name, provider="Tripo", front_rotation=-pi / 2, delight=delight,
            )
        except Exception as error:
            raise RuntimeError(f"{error} [Tripo {task_id}]") from error
    activate_conversion_result(target.view_layer, uid, obj)
    push_edit_undo("Generate Tripo Model")
    return obj
