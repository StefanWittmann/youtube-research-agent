"""Docker-Dateien: Geheimnisse und Daten kommen nie ins Image, das Modell wird auf dem Mac gesucht."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_dockerignore_schliesst_geheimnisse_und_daten_aus():
    lines = {line.strip() for line in (ROOT / ".dockerignore").read_text().splitlines()}
    for pattern in (".env", "data/", "intern/", "handoffs/", ".git/"):
        assert pattern in lines


def test_compose_sucht_modell_auf_dem_mac_und_schaltet_neuverbindung_ab():
    compose = (ROOT / "docker-compose.yml").read_text()
    assert "host.docker.internal:8000" in compose
    assert 'RECONNECT: "off"' in compose
    assert "YTAGENT_DATA_DIR: /data" in compose
    assert '"127.0.0.1:8100:8100"' in compose


def test_container_startet_auf_allen_adressen():
    dockerfile = (ROOT / "Dockerfile").read_text()
    assert '"--host", "0.0.0.0"' in dockerfile
    assert "YTAGENT_DATA_DIR=/data" in dockerfile
