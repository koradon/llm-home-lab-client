import shutil
from typing import Any

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class ContractHook(BuildHookInterface[Any]):
    PLUGIN_NAME = "custom"

    def initialize(self, version: str, build_data: dict[str, Any]) -> None:
        shutil.copyfile(
            f"{self.root}/contract/openapi-v1.json",
            f"{self.root}/src/llm_home_lab_client/openapi-v1.json",
        )
