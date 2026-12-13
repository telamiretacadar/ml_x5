"""Запускает ноутбук в отдельном окружении из папки проекта."""

import os
from pathlib import Path
import subprocess
import sys


def main():
    if sys.version_info < (3, 12):
        sys.exit("Для проекта нужен Python 3.12 или новее. Мы проверяли на Python 3.12.")

    project = Path(__file__).resolve().parent
    python = project / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        print("Создаём отдельное окружение для проекта...", flush=True)
        subprocess.run([sys.executable, "-m", "venv", ".venv"], cwd=project, check=True)

    print("Проверяем и устанавливаем библиотеки из requirements.txt...", flush=True)
    subprocess.run(
        [python, "-m", "pip", "install", "--disable-pip-version-check", "-q", "-r", "requirements.txt"],
        cwd=project, check=True,
    )
    print("Открываем RetailHero.ipynb в JupyterLab...", flush=True)
    subprocess.run(
        [python, "-m", "jupyterlab", "--LabApp.default_url=/lab/tree/RetailHero.ipynb", *sys.argv[1:]],
        cwd=project, check=True,
    )


if __name__ == "__main__":
    main()
