import subprocess

from bhaskera.launcher import credits


def test_gpu_minutes_from_sshare_become_hours():
    text = "dlapp||cpu=6000000,gres/gpu=600000|cpu=1200000,gres/gpu=150000,mem=9\n dlapp|kishor|||\n"
    c = credits.from_sshare(text)
    assert c == {"used": 2500.0, "total": 10000.0, "unit": "GPU hours", "source": "slurm"}


def test_billing_then_cpu_when_no_gpu_limit():
    assert credits.from_sshare("a||billing=600|billing=60\n")["unit"] == "billing hours"
    assert credits.from_sshare("a||cpu=600|cpu=60,gres/gpu=6\n")["unit"] == "CPU hours"


def test_no_limit_reports_use_without_total():
    c = credits.from_sshare("a|||cpu=120,gres/gpu=600\n")
    assert c["total"] is None and c["used"] == 10.0 and c["unit"] == "GPU hours"
    assert credits.from_sshare("a|||\n") is None and credits.from_sshare("") is None


def test_site_command_json_or_words():
    assert credits.from_command_output('{"used": 5, "total": 20, "unit": "credits"}')["total"] == 20.0
    assert credits.from_command_output("120 1000 GPU-hours") == {"used": 120.0, "total": 1000.0, "unit": "GPU hours", "source": "site"}
    assert credits.from_command_output("nonsense") is None


def test_status_prefers_site_command_and_quotes_the_account():
    seen = []

    def run(cmd, **kw):
        seen.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="30 100 GPU-hours" if kw.get("shell") else "")
    s = credits.status("acc; rm -rf /", "mybal {account}", run)
    assert s["free"] == 70.0 and s["account"] == "acc; rm -rf /"
    assert seen[0] == "mybal 'acc; rm -rf /'"


def test_status_falls_back_to_sshare_and_survives_no_slurm():
    def run(cmd, **kw):
        if kw.get("shell"):
            return subprocess.CompletedProcess(cmd, 1, stdout="")
        return subprocess.CompletedProcess(cmd, 0, stdout="a||gres/gpu=6000|gres/gpu=600\n")
    assert credits.status("a", "broken", run)["free"] == 90.0

    def boom(*a, **k):
        raise FileNotFoundError("sshare")
    assert "error" in credits.status("a", "", boom)
