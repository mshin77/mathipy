"""Visual model classification for math assessment images."""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from hashlib import md5
from pathlib import Path
from statistics import median
from typing import Any

from mathipy._api import ProviderRefusalError, ProviderUnavailableError, VisionAPIClient
from mathipy.visual import (
    _is_set,
    visual_function_definitions,
    visual_functions,
    visual_model_definitions,
    visual_models,
    visual_subtypes,
)

logger = logging.getLogger(__name__)

_type_lines = "\n".join(f"- {m}: {visual_model_definitions[m]}" for m in visual_models)
_function_lines = "\n".join(f"- {f}: {visual_function_definitions[f]}"
                            for f in visual_functions)

_subtype_lines = "\n".join(f"- {m}: {', '.join(v)}" for m, v in visual_subtypes.items())

_example = json.dumps(
    {m: (m == "bar_graph" or m == "table") for m in visual_models}
    | {"visual_type": "bar_graph", "visual_subtype": None, "function": "essential",
       "figure_box": [0.08, 0.21, 0.74, 0.66], "option_boxes": [],
       "option_visual_type": None},
    indent=None,
)

image_positions = {
    "stem": "part of the question stimulus, shown before any answer choices",
    "option": "one answer choice of a multiple-choice item",
    "additional": "supplementary material printed apart from the question, such as a "
                  "manipulative sheet or a reference page",
    "page_scan": "a screenshot of the whole item: question text, any stimulus figure, "
                 "answer choices, and response controls together",
}

classify_system_prompt = (
    "Role: expert classifier of K-12 math assessment visual representations."
)

classify_user_prompt = f"""For this math assessment item image, identify which visual representations are present.
Return a JSON object with boolean values for each type, plus a "visual_type" field for the form the image is mainly built from,
plus a "function" field for the instructional role of the image:
{_function_lines}
Return "no_visual" for "function" exactly when "visual_type" is text_only, that is
when the image carries no figure at all: a screenshot of prose, an answer interface,
or a bare fragment of notation. An image that is itself a figure, including a cropped
figure filling the frame, always takes essential or non_essential even when "figure_box"
is null. Never pair text_only with essential or non_essential, and never pair a figure
type with no_visual.

Types:
{_type_lines}

Also return "visual_subtype" when the primary type is one of the following and the
image shows the named variant, otherwise null:
{_subtype_lines}

Also return "figure_box": the rectangle containing the mathematical figure, as
[left, top, right, bottom] in fractions of image width and height, where 0,0 is
the top-left corner. The box must contain the figure together with its own
title, axis labels, tick labels, legend and callout labels, and must NOT contain
the item's prose, the answer options, or any response control (buttons, entry
boxes, radio buttons). Return "figure_box": null when the image carries no
figure - when it is a screenshot of text, an answer interface, or a fragment of
notation on a text baseline.

When the answer choices are themselves graphics rather than text, return
"option_boxes": a list of one rectangle per choice, in the same coordinate
form. Four small graphs offered as four choices are four option boxes, not one
figure. Return an empty list when the choices are text. When option_boxes is not
empty, also return "option_visual_type": the type the graphic choices are mainly
built from; otherwise null.

Example response, showing the required format only. Its values are not a
recommended answer:
{_example}

Return ONLY valid JSON, nothing else."""


def _normalize_label(value: Any) -> str:
    """Fold a returned label to the spelling the typology uses."""
    if not isinstance(value, str):
        return ""
    return re.sub(r"[\s-]+", "_", value.strip().lower())


_MIN_BOX_AREA = 0.01
_MIN_OPTION_BOX_AREA = 0.0025
_MAX_BOX_AREA = 0.98


def _parse_box(value: Any, min_area: float = _MIN_BOX_AREA) -> list[float] | None:
    """Validate a returned figure box, or None if it cannot be trusted."""
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        left, top, right, bottom = (float(v) for v in value)
    except (TypeError, ValueError):
        return None
    if not all(0.0 <= v <= 1.0 for v in (left, top, right, bottom)):
        return None
    if right <= left or bottom <= top:
        return None
    if not min_area <= (right - left) * (bottom - top) <= _MAX_BOX_AREA:
        return None
    return [left, top, right, bottom]


def _parse_boxes(value: Any) -> list[list[float]]:
    """Validate a list of option-choice boxes, dropping any that fail."""
    if not isinstance(value, (list, tuple)):
        return []
    return [box for box in (_parse_box(v, _MIN_OPTION_BOX_AREA) for v in value) if box]


def _position_note(position: str | None) -> str:
    if not position:
        return ""
    note = f"\n\nWhere this image sits in the item: {image_positions.get(position, position)}."
    if position == "page_scan":
        note += (" Judge the flags, visual_type, visual_subtype and function from the "
                 "stimulus figure alone, never from the answer choices or response "
                 "controls; return text_only when the only graphics are the answer "
                 "choices. figure_box encloses the stimulus figure alone.")
    return note


def _build_user_prompt(item_text: str | None = None, position: str | None = None) -> str:
    prompt = classify_user_prompt + _position_note(position)
    if item_text is None:
        return prompt
    return (prompt
            + f'\n\nReturn only the JSON classification of the image. Do not answer, solve, or '
              'choose among anything in the quoted text below. Judge the "function" field '
              'against it, and use it only to name what marks already in the image represent, '
              'as points named as the corners of a square are the vertices of a polygon. Never '
              'introduce a form the image does not show, and never take the type from the item '
              'topic: a map carrying drawn roads is a picture, and a rectangle in an item about '
              'area is polygon, not area_model.'
              f'\n<<<ITEM TEXT>>>\n{item_text}\n<<<END>>>')


prompt_hash = md5((classify_system_prompt + _build_user_prompt("", "page_scan")
                   + json.dumps(image_positions, sort_keys=True))
                  .encode("utf-8")).hexdigest()[:12]


class VisualModelClassifier(VisionAPIClient):
    """Classify which visual model types appear in an assessment image."""

    def classify(self, source: str | Path | bytes, votes: int = 1,
                 item_text: str | None = None,
                 position: str | None = None) -> dict[str, Any]:
        """Classify visual models present in the image.

        Args:
            source: Image file path, URL, or bytes.
            votes: Number of classification calls; results are merged by
                majority (flags) and mode (primary, function). Vote ``i`` sends
                ``seed + i`` to providers that take a seed (Gemini, OpenAI), so
                votes can differ while a run stays reproducible.
            item_text: Item text. The function label compares image content
                against it; without it the label rests on the image alone.
            position: Where the image sits. A key of ``image_positions`` adds its
                description to the prompt; any other label is passed as written.
                A ``page_scan`` is typed from its stimulus figure alone.

        Returns:
            Dict with a boolean per model type, ``"visual_type"``, ``"visual_subtype"``,
            ``"function"``, ``"option_visual_type"``, ``"model_count"``, ``"position"``,
            ``"text_withheld"``, and ``"type_tie"``, which is True when two or more
            types shared the top vote and the earliest vote among them was kept."""
        if position is not None and (not isinstance(position, str) or not position.strip()):
            raise ValueError("position must be a non-empty label or None")
        image_b64, mime_type = self._prepare_image(source)

        results, refused, failed = [], None, None
        for i in range(max(1, votes)):
            try:
                results.append(self._seeded_vote(i, image_b64, mime_type, item_text, position))
            except ProviderUnavailableError as err:
                failed = err
                logger.warning("vote dropped: %s", err)
            except ProviderRefusalError as err:
                refused = err
                logger.warning("vote dropped: %s", err)
            except RuntimeError as err:
                failed = err
                logger.warning("vote dropped: %s", err)
        withheld = False
        if not results and item_text and refused is not None:
            for i in range(max(1, votes)):
                try:
                    results.append(self._seeded_vote(i, image_b64, mime_type, None, position))
                except ProviderUnavailableError as err:
                    failed = err
                except ProviderRefusalError as err:
                    refused = err
                except RuntimeError as err:
                    failed = err
            withheld = bool(results)
            if withheld:
                logger.warning("item text withheld after refusal; figure classified alone")
        if not results:
            raise refused or failed
        raws = [r.pop("raw", None) for r in results]
        merged = results[0] | {"type_tie": False} if len(results) == 1 else self._merge_votes(results)
        return (merged | self.provenance() | self._vote_agreement(results, merged)
                | {"votes": max(1, votes), "vote_raw": raws, "prompt_hash": prompt_hash,
                   "text_withheld": withheld, "position": position})

    def _seeded_vote(self, vote: int, *args) -> dict[str, Any]:
        """One vote, sent with ``seed + vote`` so repeat votes can differ reproducibly."""
        base_seed = self.seed
        if base_seed is not None:
            self.seed = base_seed + vote
        try:
            return self._classify_once(*args)
        finally:
            self.seed = base_seed

    def _classify_once(self, image_b64: str, mime_type: str,
                       item_text: str | None = None,
                       position: str | None = None) -> dict[str, Any]:
        raw = self._call(image_b64, mime_type,
                   system_prompt=classify_system_prompt,
                   user_prompt=_build_user_prompt(item_text, position),
                   json_output=True)
        return self._parse_classify_response(raw) | {"raw": raw}

    @staticmethod
    def text_only_result() -> dict[str, Any]:
        """Return a classification result for an item carrying no image."""
        result = {m: False for m in visual_models}
        result["text_only"] = True
        result.update({"visual_type": "text_only", "visual_subtype": None,
                       "function": "no_visual", "model_count": 1, "figure_box": None,
                       "option_boxes": [], "option_visual_type": None,
                       "type_tie": False, "parsed": True, "status": "ok"})
        return result

    @staticmethod
    def fallback_result(status: str = "unparseable") -> dict[str, Any]:
        """Return an all-False classification for failed or unparseable calls.

        Args:
            status: Why no classification is carried. "unparseable" means the
                response could not be read; "empty" means it was read and named
                nothing, which is a verdict about the image rather than a
                failure of the call. Retrying is worthwhile for the first and
                pointless for the second, and ``parsed`` alone cannot tell
                them apart."""
        result = {m: False for m in visual_models}
        result.update({"visual_type": None, "visual_subtype": None, "function": None,
                       "model_count": 0, "figure_box": None, "option_boxes": [],
                       "option_visual_type": None, "type_tie": False,
                       "parsed": False, "status": status})
        return result

    @staticmethod
    def _merge_votes(results: list[dict[str, Any]]) -> dict[str, Any]:
        """Merge repeat calls, dropping failed ones before the vote."""
        usable = [r for r in results if r.get("parsed", True)]
        if not usable:
            statuses = {r.get("status", "unparseable") for r in results}
            return VisualModelClassifier.fallback_result(
                "empty" if statuses == {"empty"} else "unparseable")

        n = len(usable)
        entry: dict[str, Any] = {
            m: sum(r[m] for r in usable) * 2 > n for m in visual_models
        }
        def mode(rows, field):
            # an unrecognized (None) label never outvotes a real one
            labels = Counter(r.get(field) for r in rows if r.get(field) is not None)
            return labels.most_common(1)[0][0] if labels else None

        type_votes = Counter(r.get("visual_type") for r in usable if r.get("visual_type") is not None)
        top_type = max(type_votes.values(), default=0)
        tied_types = [t for t in type_votes if type_votes[t] == top_type]
        entry["visual_type"] = tied_types[0] if tied_types else None
        entry["type_tie"] = len(tied_types) > 1
        same_type = [r for r in usable if r.get("visual_type") == entry["visual_type"]]
        for field in ("function", "visual_subtype"):
            entry[field] = mode(same_type, field)
        entry["model_count"] = sum(entry[m] for m in visual_models)
        boxes = [r["figure_box"] for r in same_type if r.get("figure_box")]
        entry["figure_box"] = ([median(c) for c in zip(*boxes)]
                               if len(boxes) * 2 > len(same_type) else None)
        n_boxes = lambda r: len(r.get("option_boxes") or [])  # noqa: E731
        widest = max(usable, key=n_boxes)
        typed = [r for r in usable if n_boxes(r) and r.get("option_visual_type")]
        type_votes = Counter(r["option_visual_type"] for r in typed)
        top = max(type_votes.values(), default=0)
        modal = [r for r in typed if type_votes[r["option_visual_type"]] == top]
        entry["option_boxes"] = widest.get("option_boxes") or []
        entry["option_visual_type"] = max(modal, key=n_boxes, default={}).get("option_visual_type")
        entry["parsed"] = True
        entry["status"] = "ok"
        return VisualModelClassifier._reconcile(entry)

    @staticmethod
    def _vote_agreement(results: list[dict[str, Any]], merged: dict[str, Any]) -> dict[str, Any]:
        """Record each vote and its agreement with the merged labels."""
        usable = [r for r in results if r.get("parsed", True)]
        share = lambda field: (round(sum(r.get(field) == merged.get(field) for r in usable)  # noqa: E731
                                     / len(usable), 3) if usable else None)
        return {"vote_types": [r.get("visual_type") for r in results],
                "vote_functions": [r.get("function") for r in results],
                "type_agreement": share("visual_type"),
                "function_agreement": share("function")}

    @staticmethod
    def _reconcile(entry: dict[str, Any]) -> dict[str, Any]:
        """Make ``primary`` consistent with the flags it is drawn from."""
        primary = entry.get("visual_type")
        if primary in visual_models and not entry[primary]:
            entry[primary] = True
            entry["model_count"] = sum(entry[m] for m in visual_models)
        return entry

    @staticmethod
    def _strip_code_fence(raw: str) -> str:
        """Remove a markdown fence without assuming it is well formed."""
        cleaned = re.sub(r"^```(?:json|JSON)?[ \t]*\r?\n?", "", raw.strip())
        return re.sub(r"\r?\n?```\s*$", "", cleaned).strip()

    @staticmethod
    def _parse_classify_response(raw: str) -> dict[str, Any]:
        cleaned = VisualModelClassifier._strip_code_fence(raw or "")

        parsed = None
        start = cleaned.find("{")
        if start >= 0:
            decoder = json.JSONDecoder()
            try:
                parsed, _ = decoder.raw_decode(cleaned[start:])
            except json.JSONDecodeError:
                parsed = None
        if not isinstance(parsed, dict):
            logger.warning("Unparseable classify response; the call is worth retrying")
            return VisualModelClassifier.fallback_result("unparseable")

        entry: dict[str, Any] = {m: _is_set(parsed.get(m, False)) for m in visual_models}

        primary = _normalize_label(parsed.get("visual_type"))
        if primary and primary not in visual_models:
            logger.warning("unrecognized primary %r; recording as unclassified", primary)
            primary = None

        function = _normalize_label(parsed.get("function")) or None
        if function == "null":
            function = None
        elif function and function not in visual_functions:
            function = "unknown"
        if primary == "text_only":
            function = "no_visual"
        elif primary and function == "no_visual":
            function = "unknown"

        box = _parse_box(parsed.get("figure_box"))
        option_boxes = _parse_boxes(parsed.get("option_boxes"))
        subtype = _normalize_label(parsed.get("visual_subtype"))
        subtype = subtype if subtype in visual_subtypes.get(primary, []) else None
        option_type = _normalize_label(parsed.get("option_visual_type"))
        option_type = (option_type if option_boxes and option_type in visual_models
                       and option_type != "text_only" else None)

        if not (primary or any(entry.values()) or box or option_boxes):
            logger.info("Classify response named no visual model; the image carries none")
            return VisualModelClassifier.fallback_result("empty")

        entry.update({
            "visual_type": primary or None,
            "visual_subtype": subtype,
            "function": function,
            "model_count": sum(entry[m] for m in visual_models),
            "figure_box": box,
            "option_boxes": option_boxes,
            "option_visual_type": option_type,
            "parsed": True,
            "status": "ok",
        })
        return VisualModelClassifier._reconcile(entry)
