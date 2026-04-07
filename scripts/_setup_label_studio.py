"""Set up the Label Studio project via the API.

Creates a user, project with the labeling config, and imports all screenshots.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from balatro.vision.api_client import LabelStudioClient, LabelStudioConfig

PROJECT_NAME = "balatro-entities"
SCREENSHOTS_DIR = Path("vision_data/screenshots")
CONFIG_FILE = Path("vision_data/label_studio_config.xml")


def main() -> None:
    print("Setting up Label Studio project...")
    print()

    client = LabelStudioClient()
    client._session = __import__("requests").Session()
    client.signup_and_login()

    config_xml = CONFIG_FILE.read_text(encoding="utf-8")
    project_id = client.create_project(PROJECT_NAME, config_xml)
    print(f"Project: '{PROJECT_NAME}' (id={project_id})")

    # Update the client config to use the newly created project
    client._cfg.project_id = project_id

    screenshots = sorted(SCREENSHOTS_DIR.glob("*.png"))
    if not screenshots:
        print("No PNG screenshots found.")
    else:
        tasks = [
            {"data": {"image": f"/data/local-files/?d=screenshots/{f.name}"}}
            for f in screenshots
        ]
        imported = client.import_tasks(tasks)
        print(f"Total imported: {imported} tasks")

    # Verification
    headers = client.api_headers()
    r = client.session.get(
        f"{client._cfg.url}/api/projects/{project_id}/",
        headers=headers,
    )
    if r.status_code == 200:
        project = r.json()
        print()
        print("=" * 50)
        print("VERIFICATION")
        print("=" * 50)
        print(f"  Project:      {project.get('title')}")
        print(f"  Task count:   {project.get('task_number', '?')}")
        config = project.get("label_config", "")
        print(f"  Config set:   {'RectangleLabels' in config}")
        labels = re.findall(r'value="([^"]+)"', config)
        label_names = [lbl for lbl in labels if lbl != "$image"]
        print(f"  Labels ({len(label_names)}): {', '.join(label_names)}")
        print()
        print(f"  URL: {client._cfg.url}/projects/{project_id}/")
        print()

    print("Setup complete. Open your browser to start annotating:")
    print(f"  {client._cfg.url}/projects/{project_id}/")


if __name__ == "__main__":
    main()
