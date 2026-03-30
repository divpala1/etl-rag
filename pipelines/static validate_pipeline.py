"""
Validates a Lookup operator configuration dict against all documented
configuration rules. Validation is done in pure Python — no LLM call
required, making it fast and deterministic.

Rules enforced (from the documentation):
    1.  executionMode must be "Batch" or "Streaming"
    2.  lookupSource.type must be "Dragonfly" or "RDBMS"
    3.  joinConditions must have at least 1 element
    4.  In Batch mode: refreshPolicy must be "OnStartup", TTL not allowed
    5.  In Streaming mode: if cache enabled, TTL is mandatory (60–86400)
    6.  Cache size must not exceed maximums (Dragonfly: 1M, RDBMS: 100K)
    7.  connectionId and tableName are mandatory in lookupSource
    8.  outputMapping.mode must be "SelectedFields" or "AllFields"
    9.  If mode is "SelectedFields", fields array must be non-empty
    10. errorHandling.onNoMatch must be a valid value
    11. If onNoMatch is "UseDefaults", defaultValues must be present

Usage
-----
    validator = ValidatePipeline()

    # From a dict (used internally by GeneratePipeline)
    errors = validator.validate(config_dict)

    # From a JSON string (used by the CLI / orchestrator)
    errors = validator.validate_json_string('{"operatorType": ...}')

    if errors:
        for e in errors:
            print("❌", e)
    else:
        print("✅ Configuration is valid.")
"""

import json
from typing import Dict, List, Union

from config.constants import (
    DRAGONFLY_MAX_CACHE,
    RDBMS_MAX_CACHE,
    TTL_MAX,
    TTL_MIN,
    VALID_EXECUTION_MODES,
    VALID_JOIN_OPERATORS,
    VALID_ON_NO_MATCH,
    VALID_OUTPUT_MODES,
    VALID_REFRESH_POLICIES,
    VALID_SOURCE_TYPES,
)


class ValidatePipeline:
    """
    Validates a Lookup operator configuration dict against all schema rules.

    No constructor arguments are needed — all rules come from constants.py.
    """

    def validate(self, config: Dict) -> List[str]:
        """
        Validate a configuration dict and return a list of error strings.

        Parameters
        ----------
        config : dict
            Parsed Lookup operator configuration.

        Returns
        -------
        List[str]
            Empty list if valid; one human-readable string per error otherwise.
        """
        errors: List[str] = []

        # -- Top-level operatorType (informational, not blocking) ----------
        if config.get("operatorType") != "Lookup":
            errors.append(
                f"operatorType should be 'Lookup', got: {config.get('operatorType')!r}"
            )

        # -- executionMode -------------------------------------------------
        mode = config.get("executionMode")
        if mode not in VALID_EXECUTION_MODES:
            errors.append(
                f"executionMode must be one of {sorted(VALID_EXECUTION_MODES)}, got: {mode!r}"
            )
            mode = None  # prevent cascading errors that depend on mode

        # -- lookupSource --------------------------------------------------
        source = config.get("lookupSource", {})
        if not isinstance(source, dict):
            errors.append("lookupSource must be an object.")
            source = {}

        source_type = source.get("type")
        if source_type not in VALID_SOURCE_TYPES:
            errors.append(
                f"lookupSource.type must be one of {sorted(VALID_SOURCE_TYPES)}, got: {source_type!r}"
            )
            source_type = None

        if not source.get("connectionId"):
            errors.append("lookupSource.connectionId is mandatory and cannot be empty.")
        if not source.get("tableName"):
            errors.append("lookupSource.tableName is mandatory and cannot be empty.")

        # -- joinConditions ------------------------------------------------
        join_conds = config.get("joinConditions", [])
        if not isinstance(join_conds, list) or len(join_conds) == 0:
            errors.append("joinConditions must be a non-empty array.")
        else:
            for i, cond in enumerate(join_conds):
                if not isinstance(cond, dict):
                    errors.append(f"joinConditions[{i}] must be an object.")
                    continue
                if not cond.get("sourceField"):
                    errors.append(f"joinConditions[{i}].sourceField is required.")
                if not cond.get("lookupField"):
                    errors.append(f"joinConditions[{i}].lookupField is required.")
                op = cond.get("operator")
                if op not in VALID_JOIN_OPERATORS:
                    errors.append(
                        f"joinConditions[{i}].operator must be one of "
                        f"{sorted(VALID_JOIN_OPERATORS)}, got: {op!r}"
                    )

        # -- cacheSettings -------------------------------------------------
        cache = config.get("cacheSettings", {})
        if not isinstance(cache, dict):
            errors.append("cacheSettings must be an object.")
            cache = {}

        cache_enabled = cache.get("enabled", False)
        cache_size    = cache.get("size")
        ttl           = cache.get("ttl")
        refresh       = cache.get("refreshPolicy")

        # Cache size limits
        if cache_size is not None:
            if source_type == "Dragonfly" and cache_size > DRAGONFLY_MAX_CACHE:
                errors.append(
                    f"cacheSettings.size exceeds Dragonfly maximum of "
                    f"{DRAGONFLY_MAX_CACHE:,}. Got: {cache_size:,}"
                )
            elif source_type == "RDBMS" and cache_size > RDBMS_MAX_CACHE:
                errors.append(
                    f"cacheSettings.size exceeds RDBMS maximum of "
                    f"{RDBMS_MAX_CACHE:,}. Got: {cache_size:,}"
                )
            if cache_size < 1:
                errors.append("cacheSettings.size must be at least 1.")

        # Refresh policy
        if refresh is not None and refresh not in VALID_REFRESH_POLICIES:
            errors.append(
                f"cacheSettings.refreshPolicy must be one of "
                f"{sorted(VALID_REFRESH_POLICIES)}, got: {refresh!r}"
            )

        # Mode-specific cache rules
        if mode == "Batch":
            if ttl is not None:
                errors.append(
                    "cacheSettings.ttl is not supported in Batch mode. "
                    "Remove it or switch to Streaming mode."
                )
            if refresh and refresh != "OnStartup":
                errors.append(
                    f"In Batch mode, cacheSettings.refreshPolicy must be 'OnStartup', "
                    f"got: {refresh!r}"
                )

        elif mode == "Streaming":
            if cache_enabled:
                if ttl is None:
                    errors.append(
                        "cacheSettings.ttl is mandatory in Streaming mode when cache is enabled."
                    )
                elif not isinstance(ttl, (int, float)) or not (TTL_MIN <= ttl <= TTL_MAX):
                    errors.append(
                        f"cacheSettings.ttl must be between {TTL_MIN} and {TTL_MAX} seconds, "
                        f"got: {ttl!r}"
                    )

        # -- outputMapping -------------------------------------------------
        output = config.get("outputMapping", {})
        if not isinstance(output, dict):
            errors.append("outputMapping must be an object.")
            output = {}

        out_mode = output.get("mode")
        if out_mode not in VALID_OUTPUT_MODES:
            errors.append(
                f"outputMapping.mode must be one of {sorted(VALID_OUTPUT_MODES)}, "
                f"got: {out_mode!r}"
            )
        elif out_mode == "SelectedFields":
            fields = output.get("fields", [])
            if not isinstance(fields, list) or len(fields) == 0:
                errors.append(
                    "outputMapping.fields must be a non-empty array when mode is 'SelectedFields'."
                )

        # -- errorHandling -------------------------------------------------
        err_handling = config.get("errorHandling", {})
        if not isinstance(err_handling, dict):
            errors.append("errorHandling must be an object.")
            err_handling = {}

        on_no_match = err_handling.get("onNoMatch")
        if on_no_match not in VALID_ON_NO_MATCH:
            errors.append(
                f"errorHandling.onNoMatch must be one of {sorted(VALID_ON_NO_MATCH)}, "
                f"got: {on_no_match!r}"
            )
        elif on_no_match == "UseDefaults":
            if not err_handling.get("defaultValues"):
                errors.append(
                    "errorHandling.defaultValues is required when onNoMatch is 'UseDefaults'."
                )

        return errors

    def validate_json_string(self, json_string: str) -> List[str]:
        """
        Parse a raw JSON string and validate it.

        Convenience wrapper for CLI / orchestrator use where the user
        provides raw JSON text rather than a pre-parsed dict.

        Parameters
        ----------
        json_string : str
            A JSON string representing a Lookup operator configuration.

        Returns
        -------
        List[str]
            Validation errors, or a parse error if JSON is malformed.
        """
        # Strip markdown fences if pasted from a code block
        text = json_string.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            text  = "\n".join(
                line for line in lines
                if not line.strip().startswith("```")
            ).strip()

        try:
            config = json.loads(text)
        except json.JSONDecodeError as exc:
            return [f"Invalid JSON — could not parse: {exc}"]

        if not isinstance(config, dict):
            return ["Configuration must be a JSON object (dict)."]

        return self.validate(config)
    