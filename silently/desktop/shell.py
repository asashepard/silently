"""Main desktop orchestrator and frozen app entrypoint for Silently."""

from __future__ import annotations

import argparse
import ctypes
import json
import multiprocessing
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request


def _redirect_stdio_if_missing() -> None:
    """Redirect None stdout/stderr (Windows console=False frozen builds) to logs/desktop.log."""
    if sys.stdout is not None and sys.stderr is not None:
        return
    from silently import paths

    logs_dir = getattr(paths, "LOGS_DIR", os.path.join(paths.DATA_DIR, "logs"))
    os.makedirs(logs_dir, exist_ok=True)
    log_path = os.path.join(logs_dir, "desktop.log")
    log_f = open(log_path, "a", encoding="utf-8", errors="replace", buffering=1)
    if sys.stdout is None:
        sys.stdout = log_f
    if sys.stderr is None:
        sys.stderr = log_f


def _dispatch_worker_if_requested(argv: list[str]) -> bool:
    """Fast-path `--worker <module> [args...]` before importing any GUI frameworks."""
    if len(argv) < 2 or argv[0] != "--worker":
        return False
    worker_log = os.environ.get("SILENTLY_WORKER_LOG", "").strip()
    if worker_log:
        try:
            os.makedirs(os.path.dirname(worker_log), exist_ok=True)
            log_f = open(worker_log, "a", encoding="utf-8", errors="replace", buffering=1)
            sys.stdout = log_f
            sys.stderr = log_f
        except Exception:
            pass
    mod_name = argv[1]
    rest = argv[2:]
    if mod_name in ("enroll", "silently.enroll.enroll"):
        from silently.enroll import enroll

        sys.argv = ["silently.enroll.enroll", *rest]
        enroll.main()
        return True
    if mod_name in ("web", "silently.demo.web"):
        from silently.demo import web

        sys.argv = ["silently.demo.web", *rest]
        web.main()
        return True
    if mod_name in ("runner", "silently.demo.runner"):
        from silently.demo import runner

        sys.argv = ["silently.demo.runner", *rest]
        runner.main()
        return True
    if mod_name in ("pill", "silently.desktop.pill"):
        from silently.desktop import pill

        sys.argv = ["silently.desktop.pill", *rest]
        pill.main()
        return True
    sys.exit(f"Unknown worker module: {mod_name}")


def _enable_dpi_awareness() -> None:
    if sys.platform != "win32":
        return
    try:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
        if hasattr(user32, "SetProcessDpiAwarenessContext"):
            if user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
                return
    except Exception:
        pass
    try:
        shcore = ctypes.WinDLL("shcore", use_last_error=True)
        shcore.SetProcessDpiAwareness(2)  # PROCESS_PER_MONITOR_DPI_AWARE
        return
    except Exception:
        pass
    try:
        ctypes.WinDLL("user32", use_last_error=True).SetProcessDPIAware()
    except Exception:
        pass


def _notify_existing_instance(port: int) -> bool:
    """If `127.0.0.1:port` is an existing Silently hub, ask it to show its window and return True."""
    if port <= 0:
        return False
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            pass
    except OSError:
        return False

    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/window/show",
            data=b"{}",
            headers={"Content-Type": "application/json", "Host": f"127.0.0.1:{port}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            if resp.status != 200:
                return False
            data = json.loads(resp.read().decode("utf-8"))
        return bool(
            isinstance(data, dict)
            and data.get("ok") is True
            and data.get("app") == "silently"
            and data.get("shown") is True
        )
    except Exception:
        return False


def _run_self_test(self_test_file: str = "") -> int:
    """Verify local setup server endpoints and programmatic icon encoders."""
    from silently.app import create_setup_server
    from silently.desktop import icons

    # Verify icon rendering and binary encoders
    rgba = icons.render_icon_rgba(64, badge="listening")
    assert rgba.shape == (64, 64, 4)
    png_b = icons.encode_png(rgba)
    assert png_b.startswith(b"\x89PNG\r\n\x1a\n")
    ico_b = icons.encode_ico([(16, icons.encode_png(icons.render_icon_rgba(16))), (64, png_b)])
    assert ico_b.startswith(b"\x00\x00\x01\x00")
    icns_b = icons.encode_icns([(b"ic07", icons.encode_png(icons.render_icon_rgba(128)))])
    assert icns_b.startswith(b"icns")

    shown = threading.Event()
    srv, hub = create_setup_server(port=0, fake=True, is_desktop=True, on_show_window=shown.set)
    actual_port = srv.server_port
    srv_thread = threading.Thread(target=srv.serve_forever, name="silently-self-test-http", daemon=True)
    srv_thread.start()
    try:
        for path in ("/api/desktop/status", "/api/state"):
            req = urllib.request.Request(
                f"http://127.0.0.1:{actual_port}{path}",
                headers={"Host": f"127.0.0.1:{actual_port}"},
            )
            with urllib.request.urlopen(req, timeout=10.0) as resp:
                assert resp.status == 200, f"{path} returned {resp.status}"
                payload = json.loads(resp.read().decode("utf-8"))
                assert isinstance(payload, dict), f"{path} returned non-dict JSON"
                if path == "/api/desktop/status":
                    for key in ("connected", "running", "paused", "phase", "pill_enabled", "typer_enabled"):
                        assert key in payload, f"missing key {key} in /api/desktop/status"

        req_show = urllib.request.Request(
            f"http://127.0.0.1:{actual_port}/api/window/show",
            data=b"{}",
            headers={"Content-Type": "application/json", "Host": f"127.0.0.1:{actual_port}"},
            method="POST",
        )
        with urllib.request.urlopen(req_show, timeout=5.0) as resp:
            assert resp.status == 200
        assert shown.is_set(), "/api/window/show did not invoke on_show_window"
    finally:
        hub.shutdown()
        srv.shutdown()
        srv.server_close()
        srv_thread.join(timeout=2.0)

    target_file = (self_test_file or os.environ.get("SILENTLY_SELF_TEST_FILE", "")).strip()
    if target_file:
        parent = os.path.dirname(os.path.abspath(target_file))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(target_file, "w", encoding="utf-8") as f:
            f.write("SELF_TEST_OK\n")

    print("SELF_TEST_OK", flush=True)
    return 0


def _enrich_status(hub, base: dict | None = None) -> dict:
    full: dict = {}
    if hasattr(hub, "desktop_status"):
        try:
            res = hub.desktop_status()
            if isinstance(res, dict):
                full = res
        except Exception:
            full = {}
    st = dict(full)
    if base is not None:
        st.update(base)
    elif not st:
        st = dict(hub.desktop_bridge.status())
    live_running = bool(full.get("live_running", hub.is_live_running()))
    mic_st = full.get("mic") if isinstance(full.get("mic"), dict) else hub.mic_status()
    mic_running = bool(mic_st.get("running"))
    st["live_running"] = live_running
    st["mic"] = mic_st
    st["mic_running"] = mic_running

    base_band = base.get("band") if isinstance(base, dict) and isinstance(base.get("band"), dict) else {}
    full_band = full.get("band") if isinstance(full.get("band"), dict) else {}
    mic_band = mic_st.get("band") if isinstance(mic_st.get("band"), dict) else {}
    if live_running and (base_band or full_band):
        st["band"] = dict(base_band or full_band)
    elif mic_running and mic_band:
        st["band"] = dict(mic_band)
    else:
        st["band"] = dict(full_band or base_band or {})

    if "engine" in full and not (live_running and isinstance(base, dict) and base.get("connected")):
        st["engine"] = full["engine"]
    elif not st.get("engine"):
        st["engine"] = full.get("engine", "auto")

    if "speech_style" in full and not (live_running and isinstance(base, dict) and base.get("connected")):
        st["speech_style"] = full["speech_style"]
    elif not st.get("speech_style"):
        st["speech_style"] = full.get("speech_style", "whisper")

    for k in ("hw_gain", "ble_address", "band_id", "has_fast_stt", "fast_stt_source", "update", "version"):
        if k in full:
            st[k] = full[k]
    if not live_running and mic_running:
        rms = float(mic_st.get("rms_dbfs", -120.0))
        st["level"] = max(0.0, min(1.0, (rms + 55.0) / 45.0))
    return st


def _bind_kill_on_close_job(proc: subprocess.Popen) -> int:
    """Bind a child process on Windows to a `KILL_ON_JOB_CLOSE` Job Object, returning its handle."""
    if sys.platform != "win32":
        return 0
    try:
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        kernel32.SetInformationJobObject.restype = wintypes.BOOL
        kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL

        class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [(name, ctypes.c_uint64) for name in (
                "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                "ReadTransferCount", "WriteTransferCount", "OtherTransferCount",
            )]

        class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        job = int(kernel32.CreateJobObjectW(None, None) or 0)
        if not job:
            return 0
        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = 0x00002000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ok_set = kernel32.SetInformationJobObject(
            wintypes.HANDLE(job), 9, ctypes.byref(info), ctypes.sizeof(info)
        )
        ok_assign = bool(ok_set) and bool(
            kernel32.AssignProcessToJobObject(wintypes.HANDLE(job), wintypes.HANDLE(int(proc._handle)))
        )
        if not ok_assign:
            kernel32.CloseHandle(wintypes.HANDLE(job))
            return 0
        return job
    except Exception:
        return 0


def _close_win32_handle(handle: int) -> None:
    if sys.platform != "win32" or not handle:
        return
    try:
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        kernel32.CloseHandle(wintypes.HANDLE(handle))
    except Exception:
        pass


def _spawn_pill_worker(port: int) -> tuple[subprocess.Popen, int]:
    from silently import paths

    frozen_exe = os.environ.get("SILENTLY_FROZEN_EXE")
    if getattr(paths, "IS_FROZEN", False) or frozen_exe:
        cmd = [frozen_exe or sys.executable, "--worker", "silently.desktop.pill", "--port", str(port)]
    else:
        cmd = [sys.executable, "-m", "silently.desktop.pill", "--port", str(port)]
    kwargs: dict = {"stdin": subprocess.DEVNULL}
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    proc = subprocess.Popen(cmd, **kwargs)
    job_handle = _bind_kill_on_close_job(proc)
    return proc, job_handle


def run_desktop(port: int = 8780, fake: bool = False, minimized: bool = False) -> int:
    from silently.app import create_setup_server
    from silently.desktop.pill import FloatingPill
    from silently.desktop.tray import TrayController
    from silently.desktop.window import AppWindow

    _enable_dpi_awareness()

    if _notify_existing_instance(port):
        return 0

    stop_event = threading.Event()
    pill: FloatingPill | None = None
    pill_thread: threading.Thread | None = None
    pill_proc: subprocess.Popen | None = None
    pill_job: int = 0
    window_holder: list[AppWindow] = []

    def show_window() -> None:
        if window_holder:
            window_holder[0].show()

    try:
        srv, hub = create_setup_server(
            port=port,
            fake=fake,
            is_desktop=True,
            on_show_window=show_window,
        )
    except OSError:
        if port == 0:
            raise
        srv, hub = create_setup_server(
            port=0,
            fake=fake,
            is_desktop=True,
            on_show_window=show_window,
        )
    actual_port = srv.server_port
    tray_holder: list[TrayController] = []

    def _notify(msg: str) -> None:
        if tray_holder:
            tray_holder[0].show_notification("Silently", msg)

    tray_label = "menu bar" if sys.platform == "darwin" else "tray"
    app_window = AppWindow(
        port=actual_port,
        on_first_hide_to_tray=lambda: _notify(
            f"Silently is still running in your {tray_label}. Click the {tray_label} icon anytime to reopen or quit."
        ),
    )
    window_holder.append(app_window)
    if hasattr(hub, "register_own_pid_fn"):
        hub.register_own_pid_fn(lambda: {app_window.app_pid} if app_window.app_pid else set())
    srv_thread = threading.Thread(target=srv.serve_forever, name="silently-http", daemon=True)
    srv_thread.start()

    def push_state(base: dict | None = None) -> None:
        enriched = _enrich_status(hub, base)
        if pill is not None:
            pill.update_state(enriched)
        if tray_holder:
            tray_holder[0].update_state(enriched)

    def quit_app() -> None:
        stop_event.set()
        if pill is not None:
            pill.stop()
        app_window.close_for_quit()

    if hasattr(hub, "register_quit_fn"):
        hub.register_quit_fn(quit_app)

    def start_dictating(engine: str = "auto") -> None:
        try:
            hub.launch_live(engine=engine)
            push_state()
        except (Exception, SystemExit) as e:
            msg = str(e).strip() or "Could not start dictation."
            _notify(msg)
            low = msg.lower()
            if "access code" in low or "soniox" in low:
                show_window()

    def start_fast_mode() -> None:
        start_dictating("fast")

    def start_personal_mode() -> None:
        start_dictating("personal")

    def switch_engine(engine: str) -> None:
        try:
            if hub.is_live_running() and hub.desktop_bridge.connected:
                hub.launch_live(engine=engine)
            else:
                hub.launch_live(engine=engine)
            push_state()
        except (Exception, SystemExit) as e:
            msg = str(e).strip() or "Could not switch recognition mode."
            _notify(msg)
            if "access code" in msg.lower() or "soniox" in msg.lower():
                show_window()

    def stop_dictating() -> None:
        try:
            hub.stop_live()
            if hub.mic_bridge is not None:
                hub.stop_mic()
            push_state()
        except (Exception, SystemExit) as e:
            _notify(str(e).strip() or "Could not stop dictation.")

    def reboot_band() -> None:
        try:
            res = hub.reboot_band()
            _notify(res.get("message") or "Restarting your Silently band...")
            push_state()
        except (Exception, SystemExit) as e:
            _notify(str(e).strip() or "Could not restart band.")

    def check_updates() -> None:
        try:
            st = hub.updater.check(force=True)
            push_state()
            if st.get("update_available"):
                ver = str(st.get("latest_version") or "").strip().lstrip("v")
                _notify(f"Silently v{ver} is available. Open Silently to install." if ver else "An update is available.")
                show_window()
            elif st.get("error"):
                _notify(f"Update check failed: {st['error']}")
            else:
                _notify(f"Silently v{hub.updater.current_version} is up to date.")
        except (Exception, SystemExit) as e:
            _notify(str(e).strip() or "Could not check for updates.")

    def toggle_pause_resume(resume_hf: bool) -> None:
        try:
            hub.desktop_bridge.update_settings(handsfree=resume_hf)
            push_state()
        except (Exception, SystemExit) as e:
            _notify(str(e).strip() or "Could not update listening mode.")

    def toggle_typer(enabled: bool) -> None:
        try:
            hub.desktop_bridge.update_settings(typer_enabled=enabled)
            push_state()
        except (Exception, SystemExit) as e:
            _notify(str(e).strip() or "Could not update auto-typing setting.")

    def toggle_pill(enabled: bool) -> None:
        try:
            hub.desktop_bridge.update_settings(pill_enabled=enabled)
            push_state()
        except (Exception, SystemExit) as e:
            _notify(str(e).strip() or "Could not update floating pill setting.")

    def toggle_mic(turn_on: bool) -> None:
        try:
            if turn_on:
                try:
                    hub.start_mic(monitor=False)
                except (Exception, SystemExit) as e:
                    err = str(e).strip()
                    low = err.lower()
                    if "virtual" in low or "cable" in low or "blackhole" in low or "vb-cable" in low:
                        show_window()
                        if sys.platform == "darwin":
                            _notify(
                                "Install BlackHole 2ch (or open Setup -> Wireless Microphone) to use your band in Microsoft Teams, Zoom, and Discord."
                            )
                        elif sys.platform == "win32":
                            _notify(
                                "Install VB-Cable (or open Setup -> Wireless Microphone) to use your band in Microsoft Teams, Zoom, and Discord."
                            )
                        else:
                            _notify(
                                "Install a virtual audio cable (or open Setup -> Wireless Microphone) to use your band in Microsoft Teams, Zoom, and Discord."
                            )
                    else:
                        _notify(err or "Could not start band microphone.")
            else:
                hub.stop_mic()
            push_state()
        except (Exception, SystemExit) as e:
            _notify(str(e).strip() or "Microphone toggle failed.")

    tray = TrayController(
        on_open=show_window,
        on_quit=quit_app,
        on_start_dictating=start_dictating,
        on_start_fast=start_fast_mode,
        on_start_personal=start_personal_mode,
        on_switch_engine=switch_engine,
        on_stop_dictating=stop_dictating,
        on_toggle_pause_resume=toggle_pause_resume,
        on_toggle_typer=toggle_typer,
        on_toggle_pill=toggle_pill,
        on_toggle_mic=toggle_mic,
        on_reboot_band=reboot_band,
        on_check_updates=check_updates,
    )
    tray_holder.append(tray)

    hub.desktop_bridge.add_listener(push_state)

    def watch_hub_loop() -> None:
        last_sig = None
        pdm_err_notified = False
        low_batt_notified = False
        while not stop_event.wait(0.25):
            try:
                st = _enrich_status(hub)
                mic_st = st.get("mic") or {}
                upd = st.get("update") or {}
                band = st.get("band") if isinstance(st.get("band"), dict) else {}

                pdm_state = band.get("pdm")
                if pdm_state == "err":
                    if not pdm_err_notified:
                        pdm_err_notified = True
                        _notify(f"Band microphone error detected. Try Restart Band from the {tray_label} menu.")
                else:
                    pdm_err_notified = False

                batt = band.get("battery")
                is_low_batt = bool(
                    band.get("low_battery")
                    and not band.get("vbus")
                    and batt is not None
                    and int(batt) < 15
                )
                if is_low_batt:
                    if not low_batt_notified:
                        low_batt_notified = True
                        _notify(f"Silently band battery is low ({int(batt)}%). Plug in USB-C to charge.")
                elif band.get("vbus") or batt is None or int(batt) >= 20:
                    low_batt_notified = False

                sig = (
                    bool(st.get("live_running")),
                    bool(mic_st.get("running")),
                    mic_st.get("rms_dbfs") if mic_st.get("running") else None,
                    band.get("battery"),
                    band.get("power_state"),
                    pdm_state,
                    band.get("id"),
                    st.get("engine"),
                    st.get("speech_style"),
                    bool(upd.get("update_available")),
                    bool(upd.get("dismissed")),
                    upd.get("latest_version"),
                    upd.get("phase"),
                )
                if sig != last_sig:
                    last_sig = sig
                    if pill is not None:
                        pill.update_state(st)
                    if tray_holder:
                        tray_holder[0].update_state(st)
            except Exception:
                pass

    watch_thread = threading.Thread(target=watch_hub_loop, name="silently-hub-watch", daemon=True)
    watch_thread.start()

    def on_signal(_signum, _frame) -> None:
        quit_app()

    for sig in (signal.SIGINT, getattr(signal, "SIGTERM", None)):
        if sig is not None:
            try:
                signal.signal(sig, on_signal)
            except Exception:
                pass

    try:
        use_pywebview_main = app_window.uses_pywebview
        if use_pywebview_main:
            tray.start(detached=(sys.platform == "darwin"))
            if sys.platform == "darwin":
                pill_proc, pill_job = _spawn_pill_worker(actual_port)
            else:
                pill = FloatingPill(
                    on_open_window=show_window,
                    on_toggle_pause_resume=toggle_pause_resume,
                    on_switch_engine=switch_engine,
                    on_stop_dictating=stop_dictating,
                    on_hide_pill=lambda: toggle_pill(False),
                )
                pill_thread = pill.start_thread()
            push_state()
            if not stop_event.is_set():
                if not minimized:
                    show_window()
                app_window.run_blocking(start_hidden=minimized)
        else:
            tray.start(detached=(sys.platform == "darwin"))
            pill = FloatingPill(
                on_open_window=show_window,
                on_toggle_pause_resume=toggle_pause_resume,
                on_switch_engine=switch_engine,
                on_stop_dictating=stop_dictating,
                on_hide_pill=lambda: toggle_pill(False),
            )
            push_state()
            if not stop_event.is_set():
                if not minimized:
                    threading.Thread(target=show_window, name="silently-show-initial", daemon=True).start()
                pill.run_mainloop()
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        if pill is not None:
            pill.stop()
        if pill_thread is not None and pill_thread.is_alive():
            pill_thread.join(timeout=2.5)
        if pill_proc is not None and pill_proc.poll() is None:
            try:
                pill_proc.terminate()
                pill_proc.wait(timeout=1.5)
            except Exception:
                try:
                    pill_proc.kill()
                except Exception:
                    pass
        _close_win32_handle(pill_job)
        tray.stop()
        app_window.close_for_quit()
        hub.shutdown()
        srv.shutdown()
        srv.server_close()
        srv_thread.join(timeout=2.0)

    return 0


def main(argv: list[str] | None = None) -> None:
    multiprocessing.freeze_support()
    _redirect_stdio_if_missing()

    args_list = list(sys.argv[1:] if argv is None else argv)
    if _dispatch_worker_if_requested(args_list):
        return

    ap = argparse.ArgumentParser(prog="silently desktop", description="Silently native desktop shell")
    ap.add_argument("--port", type=int, default=8780, help="local hub HTTP port (default: 8780)")
    ap.add_argument("--fake", action="store_true", help="use simulated band for testing")
    ap.add_argument("--minimized", "--tray-only", dest="minimized", action="store_true",
                    help="start in system tray / menu bar without opening window")
    ap.add_argument("--self-test", action="store_true", help="verify desktop server + icon assets and exit")
    ap.add_argument("--self-test-file", default="", help="optional path to write SELF_TEST_OK marker file")
    args = ap.parse_args(args_list)

    if args.self_test:
        raise SystemExit(_run_self_test(self_test_file=args.self_test_file))

    raise SystemExit(run_desktop(port=args.port, fake=args.fake, minimized=args.minimized))


if __name__ == "__main__":
    main()
