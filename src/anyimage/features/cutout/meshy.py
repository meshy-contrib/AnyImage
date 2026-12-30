"""Generate a textured Cutout mesh with the Meshy API."""

from base64 import b64encode
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import tomllib

import bpy
from blendjob import HTTPError

from ...common.conversion import activate_conversion_result
from ...common.image import image_base_name
from ...common.image_target import push_edit_undo
from ...runtime import require_online_access, runtime
from .generated_model import import_generated_model, save_generation_selection


MESHY_MODEL = "MESHY"
MESHY_CREDITS = 30
MESHY_MODEL_ITEM = (
    MESHY_MODEL, "Meshy", "Generate textured models from Cutout selections using the paid Meshy API", -4,
)
_MANIFEST = Path(__file__).parents[2] / "blender_manifest.toml"
USER_AGENT = f"AnyImage/{tomllib.loads(_MANIFEST.read_text(encoding='utf-8'))['version']}"


def meshy_error(response, key):
    """Explain HTTP and task failures without exposing credentials or HTML."""
    status = None
    if isinstance(response, HTTPError):
        status = response.status
        try:
            response = response.json()
        except ValueError:
            response = {"message": response.body.decode("utf-8", errors="replace")}
    if not isinstance(response, dict):
        response = {}

    code = response.get("code")
    translate = bpy.app.translations.pgettext_iface
    if status == 401:
        return translate("Meshy authentication failed. Check the API key in Any Image preferences under Cutout")
    message = str(response.get("message") or "").strip()
    if message.startswith("<"):
        message = ""
    message = message.replace(key, "***")[:500]
    if status == 402:
        explanation = translate("Meshy payment required. Check the credits and plan of your Meshy account")
        return f"{explanation}: {message}" if message else explanation
    if code == "pending_task_limit_reached":
        return translate("Meshy concurrency limit reached. Wait for a task to finish")
    if status == 429:
        return translate("Too many Meshy requests. Try again later")
    label = f"Meshy HTTP {status}" if status else "Meshy"
    if code:
        label += f" ({code})"
    return f"{label}: {message}" if message else label


def meshy_request(method, path, key, **options):
    try:
        return (yield from runtime.request(
            method, f"https://api.meshy.ai/openapi/v2/{path}",
            headers={"Authorization": f"Bearer {key}", "User-Agent": USER_AGENT}, timeout=120, **options,
        ))
    except HTTPError as error:
        raise RuntimeError(meshy_error(error, key)) from error


def download_meshy_model(task_id, key, destination):
    """Poll an existing task and download its signed URL without credentials."""
    deadline = monotonic() + 1200
    while monotonic() < deadline:
        yield from runtime.sleep(5)
        task = yield from meshy_request("GET", f"tasks/{task_id}", key)
        if task["status"] == "SUCCEEDED":
            yield 0.85, "Downloading Meshy model"
            return (yield from runtime.request(
                "GET", task["output"]["model_urls"]["glb"], headers={"User-Agent": USER_AGENT},
                output=destination, timeout=600,
            ))
        if task["status"] not in {"PENDING", "IN_PROGRESS"}:
            error = task.get("task_error") or {"message": task["status"]}
            raise RuntimeError(meshy_error(error, key))
        yield 0.1 + 0.007 * (task.get("progress") or 0), "Generating Meshy model"
    raise TimeoutError("Timed out waiting for the model")


def generate_meshy_model(target, source, path, *, key, pbr):
    """Submit one paid task and place its textured mesh at the bound selection."""
    require_online_access()
    target.require_collection()
    if not hasattr(bpy.types, "IMPORT_SCENE_OT_gltf"):
        raise RuntimeError("Enable the Blender glTF 2.0 importer before using Meshy")
    name, uid = source.name, source.session_uid
    image_name = image_base_name(source.data)
    with TemporaryDirectory(prefix="anyimage-meshy-") as folder:
        image = Path(folder) / "selection.png"
        bounds = save_generation_selection(source, path, target, image)
        yield 0.05, "Uploading selection to Meshy"
        task = yield from meshy_request("POST", "image-to-3d", key, json={
            "image_url": f"data:image/png;base64,{b64encode(image.read_bytes()).decode()}",
            "ai_model": "latest", "texture_model": "meshy-7",
            "should_texture": True, "texture_resolution": "2k", "enable_pbr": pbr,
            "should_remesh": True, "topology": "triangle", "target_polycount": 20000,
            "target_formats": ["glb"],
        })
        task_id = task["id"]
        print(f"[Any Image] Meshy task {task_id}", flush=True)
        try:
            glb = yield from download_meshy_model(task_id, key, Path(folder) / "model.glb")
            yield 0.95, "Importing Meshy model"
            # Meshy faces +Z in glTF, which is already -Y after import.
            obj = import_generated_model(
                target, glb, bounds, name, image_name, provider="Meshy", front_rotation=0, delight=False,
            )
        except Exception as error:
            raise RuntimeError(f"{error} [Meshy {task_id}]") from error
    activate_conversion_result(target.view_layer, uid, obj)
    push_edit_undo("Generate Meshy Model")
    return obj
