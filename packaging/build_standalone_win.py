#!/usr/bin/env python3
"""Offline standalone Windows packager for Silently Desktop.

Assembles a clean, self-contained `dist/Silently/` runtime without PyInstaller or
network access, compiles native x64 GUI binaries (`Silently.exe`, `Uninstall.exe`,
and `Silently-Setup.exe`) using .NET Framework `csc.exe`.
"""

from __future__ import annotations

import fnmatch
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

APP_NAME = "Silently"
APP_PUBLISHER = "Sediment Labs, Inc."
APP_URL = "https://silently.sh"

CSC_CANDIDATES = [
    Path(r"C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe"),
    Path(r"C:\Windows\Microsoft.NET\Framework\v4.0.30319\csc.exe"),
]

PYTHON_BASE_FALLBACK = (
    Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    / "Programs"
    / "Python"
    / "Python311"
)

SYSTEM32_VC_DLLS = (
    "msvcp140.dll",
    "msvcp140_1.dll",
    "msvcp140_2.dll",
    "vcruntime140.dll",
    "vcruntime140_1.dll",
)

STDLIB_EXCLUDES = {
    "site-packages",
    "test",
    "idlelib",
    "turtledemo",
    "ensurepip",
    "lib2to3",
    "venv",
    "pydoc_data",
    "__phello__",
    "__pycache__",
}

SITE_PACKAGE_PATTERNS = [
    "bleak*",
    "winrt*",
    "serial*",
    "pyserial*",
    "numpy*",
    "scipy*",
    "sounddevice*",
    "_sounddevice*",
    "cffi*",
    "_cffi_backend*",
    "pycparser*",
    "websockets*",
    "certifi*",
    "typing_extensions*",
    # Optional desktop UI packages (included if installed in .venv)
    "webview*",
    "pywebview*",
    "pystray*",
    "PIL*",
    "Pillow*",
    "bottle*",
    "proxy_tools*",
    "six*",
    "pythonnet*",
    "clr_loader*",
    "clr*",
]

TCL_KEEP_DIRS = {"tcl8", "tcl8.6", "tk8.6", "dde1.4", "reg1.3"}


def read_app_version(repo_root: Path) -> str:
    """Read `__version__` from `silently/__init__.py` (fallback `0.1.0`)."""
    init_py = repo_root / "silently" / "__init__.py"
    if init_py.is_file():
        text = init_py.read_text(encoding="utf-8", errors="replace")
        m = re.search(r'__version__\s*=\s*["\']([^"\']+)["\']', text)
        if m:
            return m.group(1).strip()
    return "0.1.0"


def numeric_assembly_version(version: str) -> str:
    """Convert semantic version like `0.2.0` or `0.2.0-rc.1` to 4-part numeric `X.Y.Z.0`."""
    core = version.split("-", 1)[0].split("+", 1)[0]
    parts = [int(p) for p in re.findall(r"\d+", core)[:4]]
    while len(parts) < 4:
        parts.append(0)
    return ".".join(str(p) for p in parts)


LAUNCHER_CS = r"""using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using System.Windows.Forms;

[assembly: AssemblyTitle("Silently")]
[assembly: AssemblyProduct("Silently")]
[assembly: AssemblyCompany("Sediment Labs, Inc.")]
[assembly: AssemblyVersion("__SILENTLY_FILE_VERSION__")]
[assembly: AssemblyFileVersion("__SILENTLY_FILE_VERSION__")]
[assembly: AssemblyInformationalVersion("__SILENTLY_APP_VERSION__")]

namespace SilentlyLauncher
{
    static class Program
    {
        private const int ATTACH_PARENT_PROCESS = -1;
        private const int JobObjectExtendedLimitInformation = 9;
        private const uint JOB_OBJECT_LIMIT_BREAKAWAY_OK = 0x00000800;
        private const uint JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000;

        [StructLayout(LayoutKind.Sequential)]
        private struct JOBOBJECT_BASIC_LIMIT_INFORMATION
        {
            public long PerProcessUserTimeLimit;
            public long PerJobUserTimeLimit;
            public uint LimitFlags;
            public UIntPtr MinimumWorkingSetSize;
            public UIntPtr MaximumWorkingSetSize;
            public uint ActiveProcessLimit;
            public UIntPtr Affinity;
            public uint PriorityClass;
            public uint SchedulingClass;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct IO_COUNTERS
        {
            public ulong ReadOperationCount;
            public ulong WriteOperationCount;
            public ulong OtherOperationCount;
            public ulong ReadTransferCount;
            public ulong WriteTransferCount;
            public ulong OtherTransferCount;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct JOBOBJECT_EXTENDED_LIMIT_INFORMATION
        {
            public JOBOBJECT_BASIC_LIMIT_INFORMATION BasicLimitInformation;
            public IO_COUNTERS IoInfo;
            public UIntPtr ProcessMemoryLimit;
            public UIntPtr JobMemoryLimit;
            public UIntPtr PeakProcessMemoryUsed;
            public UIntPtr PeakJobMemoryUsed;
        }

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool AttachConsole(int dwProcessId);

        [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
        private static extern IntPtr CreateJobObject(IntPtr lpJobAttributes, string lpName);

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool SetInformationJobObject(IntPtr hJob, int infoType, ref JOBOBJECT_EXTENDED_LIMIT_INFORMATION lpJobObjectInfo, uint cbJobObjectInfoLength);

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool AssignProcessToJobObject(IntPtr hJob, IntPtr hProcess);

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool CloseHandle(IntPtr hObject);

        private static IntPtr CreateKillOnCloseJob()
        {
            try
            {
                IntPtr job = CreateJobObject(IntPtr.Zero, null);
                if (job == IntPtr.Zero) return IntPtr.Zero;
                JOBOBJECT_EXTENDED_LIMIT_INFORMATION info = new JOBOBJECT_EXTENDED_LIMIT_INFORMATION();
                info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_BREAKAWAY_OK;
                uint size = (uint)Marshal.SizeOf(typeof(JOBOBJECT_EXTENDED_LIMIT_INFORMATION));
                if (!SetInformationJobObject(job, JobObjectExtendedLimitInformation, ref info, size))
                {
                    CloseHandle(job);
                    return IntPtr.Zero;
                }
                return job;
            }
            catch
            {
                return IntPtr.Zero;
            }
        }

        private static void TryBindToJob(IntPtr job, Process proc)
        {
            if (job == IntPtr.Zero || proc == null) return;
            try
            {
                AssignProcessToJobObject(job, proc.Handle);
            }
            catch
            {
            }
        }

        [STAThread]
        static int Main(string[] args)
        {
            string exePath = Assembly.GetExecutingAssembly().Location;
            string appDir = Path.GetDirectoryName(exePath);
            string runtimeDir = Path.Combine(appDir, "runtime");

            bool isWorker = IsWorker(args);
            bool needsConsole = !isWorker && NeedsConsole(args);
            bool useConsolePy = isWorker || needsConsole;
            string pyExe = Path.Combine(runtimeDir, useConsolePy ? "python.exe" : "pythonw.exe");
            if (!File.Exists(pyExe) && !useConsolePy)
            {
                pyExe = Path.Combine(runtimeDir, "python.exe");
            }

            if (!File.Exists(pyExe))
            {
                string err = "Silently runtime not found at: " + pyExe;
                if (needsConsole || isWorker)
                {
                    if (needsConsole) AttachConsoleIfNeeded();
                    Console.Error.WriteLine(err);
                }
                else
                {
                    MessageBox.Show(err, "Silently", MessageBoxButtons.OK, MessageBoxIcon.Error);
                }
                return 1;
            }

            List<string> fullArgs = new List<string>();
            fullArgs.Add("-m");
            fullArgs.Add("silently.desktop.shell");
            if (args != null)
            {
                for (int i = 0; i < args.Length; i++)
                {
                    fullArgs.Add(args[i]);
                }
            }

            ProcessStartInfo psi = new ProcessStartInfo();
            psi.FileName = pyExe;
            psi.Arguments = BuildArgString(fullArgs);
            psi.UseShellExecute = false;
            psi.CreateNoWindow = true;
            psi.WorkingDirectory = appDir;

            psi.EnvironmentVariables["SILENTLY_FROZEN"] = "1";
            psi.EnvironmentVariables["SILENTLY_FROZEN_EXE"] = exePath;
            psi.EnvironmentVariables["PYTHONPATH"] = appDir;
            psi.EnvironmentVariables["PYTHONHOME"] = runtimeDir;
            psi.EnvironmentVariables["PYTHONNOUSERSITE"] = "1";
            psi.EnvironmentVariables["PYTHONDONTWRITEBYTECODE"] = "1";
            psi.EnvironmentVariables["PYTHONUTF8"] = "1";

            string dllsDir = Path.Combine(runtimeDir, "DLLs");
            string existingPath = psi.EnvironmentVariables["PATH"] ?? Environment.GetEnvironmentVariable("PATH") ?? "";
            string prefixPath = runtimeDir + ";" + dllsDir + ";";
            if (!existingPath.StartsWith(prefixPath, StringComparison.OrdinalIgnoreCase))
            {
                psi.EnvironmentVariables["PATH"] = prefixPath + existingPath;
            }

            string tclDir = Path.Combine(runtimeDir, "tcl", "tcl8.6");
            string tkDir = Path.Combine(runtimeDir, "tcl", "tk8.6");
            if (Directory.Exists(tclDir))
            {
                psi.EnvironmentVariables["TCL_LIBRARY"] = tclDir;
            }
            if (Directory.Exists(tkDir))
            {
                psi.EnvironmentVariables["TK_LIBRARY"] = tkDir;
            }

            IntPtr job = CreateKillOnCloseJob();
            try
            {
                if (needsConsole)
                {
                    AttachConsoleIfNeeded();
                    psi.RedirectStandardOutput = true;
                    psi.RedirectStandardError = true;

                    using (Process proc = new Process())
                    {
                        proc.StartInfo = psi;
                        object outLock = new object();
                        proc.OutputDataReceived += delegate(object sender, DataReceivedEventArgs e)
                        {
                            if (e.Data != null)
                            {
                                lock (outLock)
                                {
                                    Console.Out.WriteLine(e.Data);
                                }
                            }
                        };
                        proc.ErrorDataReceived += delegate(object sender, DataReceivedEventArgs e)
                        {
                            if (e.Data != null)
                            {
                                lock (outLock)
                                {
                                    Console.Error.WriteLine(e.Data);
                                }
                            }
                        };
                        proc.Start();
                        TryBindToJob(job, proc);
                        proc.BeginOutputReadLine();
                        proc.BeginErrorReadLine();
                        proc.WaitForExit();
                        return proc.ExitCode;
                    }
                }

                using (Process childProc = Process.Start(psi))
                {
                    if (childProc == null)
                    {
                        if (!isWorker)
                        {
                            MessageBox.Show("Failed to launch Silently.", "Silently", MessageBoxButtons.OK, MessageBoxIcon.Error);
                        }
                        return 1;
                    }
                    TryBindToJob(job, childProc);
                    childProc.WaitForExit();
                    return childProc.ExitCode;
                }
            }
            finally
            {
                if (job != IntPtr.Zero)
                {
                    CloseHandle(job);
                }
            }
        }

        private static bool IsWorker(string[] args)
        {
            if (args == null) return false;
            for (int i = 0; i < args.Length; i++)
            {
                string a = (args[i] ?? "").Trim().ToLowerInvariant();
                if (a == "--worker")
                {
                    return true;
                }
            }
            return false;
        }

        private static bool NeedsConsole(string[] args)
        {
            if (args == null) return false;
            for (int i = 0; i < args.Length; i++)
            {
                string a = (args[i] ?? "").Trim().ToLowerInvariant();
                if (a == "--self-test" || a == "--help" || a == "-h" || a == "--version" || a == "-v" || a == "-?")
                {
                    return true;
                }
            }
            return false;
        }

        private static void AttachConsoleIfNeeded()
        {
            try
            {
                if (!Console.IsOutputRedirected)
                {
                    AttachConsole(ATTACH_PARENT_PROCESS);
                }
            }
            catch
            {
            }
        }

        private static string BuildArgString(List<string> args)
        {
            StringBuilder sb = new StringBuilder();
            for (int i = 0; i < args.Count; i++)
            {
                if (i > 0) sb.Append(' ');
                sb.Append(QuoteArg(args[i]));
            }
            return sb.ToString();
        }

        private static string QuoteArg(string arg)
        {
            if (string.IsNullOrEmpty(arg)) return "\"\"";
            bool needsQuotes = false;
            for (int i = 0; i < arg.Length; i++)
            {
                char c = arg[i];
                if (c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '"')
                {
                    needsQuotes = true;
                    break;
                }
            }
            if (!needsQuotes) return arg;

            StringBuilder sb = new StringBuilder();
            sb.Append('"');
            int backslashes = 0;
            for (int i = 0; i < arg.Length; i++)
            {
                char c = arg[i];
                if (c == '\\')
                {
                    backslashes++;
                }
                else if (c == '"')
                {
                    sb.Append('\\', backslashes * 2 + 1);
                    sb.Append('"');
                    backslashes = 0;
                }
                else
                {
                    if (backslashes > 0)
                    {
                        sb.Append('\\', backslashes);
                        backslashes = 0;
                    }
                    sb.Append(c);
                }
            }
            if (backslashes > 0)
            {
                sb.Append('\\', backslashes * 2);
            }
            sb.Append('"');
            return sb.ToString();
        }
    }
}
"""


UNINSTALL_CS = r"""using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Text;
using System.Threading;
using System.Windows.Forms;
using Microsoft.Win32;

[assembly: AssemblyTitle("Silently Uninstaller")]
[assembly: AssemblyProduct("Silently")]
[assembly: AssemblyCompany("Sediment Labs, Inc.")]
[assembly: AssemblyVersion("__SILENTLY_FILE_VERSION__")]
[assembly: AssemblyFileVersion("__SILENTLY_FILE_VERSION__")]
[assembly: AssemblyInformationalVersion("__SILENTLY_APP_VERSION__")]

namespace SilentlyUninstaller
{
    static class Program
    {
        private const string UninstallRegPath = @"Software\Microsoft\Windows\CurrentVersion\Uninstall\Silently";
        private const string ManifestFileName = "install_manifest.txt";
        private static readonly string[] FallbackKnownDirs = new string[] { "runtime", "silently", "prompts", "assets" };
        private static readonly string[] FallbackKnownFiles = new string[] { "Silently.exe", ManifestFileName };

        [STAThread]
        static int Main(string[] args)
        {
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);

            bool silent = false;
            if (args != null)
            {
                for (int i = 0; i < args.Length; i++)
                {
                    string a = (args[i] ?? "").Trim().ToLowerInvariant();
                    if (a == "/s" || a == "--silent" || a == "/silent" || a == "/verysilent")
                    {
                        silent = true;
                    }
                }
            }

            string exePath = Assembly.GetExecutingAssembly().Location;
            string installDir = Path.GetDirectoryName(exePath);

            if (!IsSafeInstallLocation(installDir))
            {
                string msg = "Refusing to uninstall from protected directory: " + installDir;
                if (silent)
                {
                    Console.Error.WriteLine(msg);
                }
                else
                {
                    MessageBox.Show(msg, "Uninstall Silently", MessageBoxButtons.OK, MessageBoxIcon.Error);
                }
                return 1;
            }

            if (!silent)
            {
                DialogResult res = MessageBox.Show(
                    "Remove Silently from:\n\n" + installDir + "\n\nYour personal recordings and settings are preserved separately.",
                    "Uninstall Silently",
                    MessageBoxButtons.YesNo,
                    MessageBoxIcon.Question
                );
                if (res != DialogResult.Yes)
                {
                    return 0;
                }
            }

            StopProcessesInDir(installDir);
            DeleteShortcuts(installDir);
            RemoveRegistryEntry(installDir);
            RemoveManifestedFiles(installDir, exePath);
            ScheduleSelfAndEmptyDirRemoval(installDir, exePath);

            if (!silent)
            {
                MessageBox.Show(
                    "Silently has been uninstalled.",
                    "Uninstall Silently",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Information
                );
            }
            return 0;
        }

        private static string NormalizePath(string path)
        {
            if (string.IsNullOrEmpty(path)) return "";
            string full = Path.GetFullPath(path);
            string root = Path.GetPathRoot(full);
            if (!string.Equals(full, root, StringComparison.OrdinalIgnoreCase))
            {
                full = full.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
            }
            return full;
        }

        private static bool IsSafeInstallLocation(string dir)
        {
            string norm = NormalizePath(dir);
            if (string.IsNullOrEmpty(norm)) return false;

            string root = Path.GetPathRoot(norm);
            if (string.Equals(norm, root, StringComparison.OrdinalIgnoreCase)) return false;

            string userProfile = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            string localAppData = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
            string oneDrive = Environment.GetEnvironmentVariable("OneDrive") ?? "";

            string[] protectedExact = new string[]
            {
                Environment.GetFolderPath(Environment.SpecialFolder.Windows),
                Environment.GetFolderPath(Environment.SpecialFolder.System),
                Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles),
                Environment.GetFolderPath(Environment.SpecialFolder.ProgramFilesX86),
                Environment.GetFolderPath(Environment.SpecialFolder.CommonProgramFiles),
                Environment.GetFolderPath(Environment.SpecialFolder.CommonProgramFilesX86),
                userProfile,
                Environment.GetFolderPath(Environment.SpecialFolder.Desktop),
                Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory),
                Environment.GetFolderPath(Environment.SpecialFolder.MyDocuments),
                string.IsNullOrEmpty(userProfile) ? "" : Path.Combine(userProfile, "Desktop"),
                string.IsNullOrEmpty(userProfile) ? "" : Path.Combine(userProfile, "Documents"),
                string.IsNullOrEmpty(userProfile) ? "" : Path.Combine(userProfile, "Downloads"),
                string.IsNullOrEmpty(userProfile) ? "" : Path.Combine(userProfile, "OneDrive"),
                string.IsNullOrEmpty(userProfile) ? "" : Path.Combine(userProfile, "OneDrive", "Desktop"),
                string.IsNullOrEmpty(userProfile) ? "" : Path.Combine(userProfile, "OneDrive", "Documents"),
                oneDrive,
                localAppData,
                string.IsNullOrEmpty(localAppData) ? "" : Path.Combine(localAppData, "Programs"),
                Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData),
                Environment.GetFolderPath(Environment.SpecialFolder.CommonApplicationData),
                Environment.GetFolderPath(Environment.SpecialFolder.Programs),
                Environment.GetFolderPath(Environment.SpecialFolder.StartMenu),
                Path.GetTempPath(),
            };

            for (int i = 0; i < protectedExact.Length; i++)
            {
                string p = NormalizePath(protectedExact[i]);
                if (!string.IsNullOrEmpty(p) && string.Equals(norm, p, StringComparison.OrdinalIgnoreCase))
                {
                    return false;
                }
            }

            string winDir = NormalizePath(Environment.GetFolderPath(Environment.SpecialFolder.Windows));
            if (!string.IsNullOrEmpty(winDir) && norm.StartsWith(winDir + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase))
            {
                return false;
            }
            return true;
        }

        private static void StopProcessesInDir(string dir)
        {
            int selfPid = Process.GetCurrentProcess().Id;
            string prefix = NormalizePath(dir).TrimEnd(Path.DirectorySeparatorChar) + Path.DirectorySeparatorChar;
            Process[] procs = Process.GetProcesses();
            for (int i = 0; i < procs.Length; i++)
            {
                Process p = procs[i];
                try
                {
                    if (p.Id == selfPid) continue;
                    string mod = p.MainModule != null ? p.MainModule.FileName : null;
                    if (!string.IsNullOrEmpty(mod) && Path.GetFullPath(mod).StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
                    {
                        p.Kill();
                        p.WaitForExit(3000);
                    }
                }
                catch
                {
                }
                finally
                {
                    p.Dispose();
                }
            }
            Thread.Sleep(250);
        }

        private static void DeleteShortcuts(string installDir)
        {
            string normInstall = NormalizePath(installDir);
            string programs = Environment.GetFolderPath(Environment.SpecialFolder.Programs);
            TryDeleteShortcutIfOwned(Path.Combine(programs, "Silently.lnk"), normInstall);

            string startSubdir = Path.Combine(programs, "Silently");
            if (Directory.Exists(startSubdir))
            {
                TryDeleteShortcutIfOwned(Path.Combine(startSubdir, "Silently.lnk"), normInstall);
                TryDeleteDirIfEmpty(startSubdir);
            }

            string desktop = Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory);
            TryDeleteShortcutIfOwned(Path.Combine(desktop, "Silently.lnk"), normInstall);
        }

        private static void TryDeleteShortcutIfOwned(string shortcutPath, string normInstall)
        {
            try
            {
                if (!File.Exists(shortcutPath)) return;
                string target = ReadShortcutTarget(shortcutPath);
                if (string.IsNullOrEmpty(target) ||
                    Path.GetFullPath(target).StartsWith(normInstall + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase))
                {
                    File.Delete(shortcutPath);
                }
            }
            catch
            {
            }
        }

        private static string ReadShortcutTarget(string shortcutPath)
        {
            try
            {
                Type shellType = Type.GetTypeFromProgID("WScript.Shell");
                if (shellType == null) return null;
                object shell = Activator.CreateInstance(shellType);
                try
                {
                    object sc = shellType.InvokeMember(
                        "CreateShortcut",
                        BindingFlags.InvokeMethod,
                        null,
                        shell,
                        new object[] { shortcutPath }
                    );
                    object target = sc.GetType().InvokeMember("TargetPath", BindingFlags.GetProperty, null, sc, null);
                    return target as string;
                }
                finally
                {
                    if (System.Runtime.InteropServices.Marshal.IsComObject(shell))
                    {
                        System.Runtime.InteropServices.Marshal.ReleaseComObject(shell);
                    }
                }
            }
            catch
            {
                return null;
            }
        }

        private static void RemoveRegistryEntry(string installDir)
        {
            try
            {
                using (RegistryKey key = Registry.CurrentUser.OpenSubKey(UninstallRegPath, false))
                {
                    if (key == null) return;
                    object loc = key.GetValue("InstallLocation");
                    if (loc is string)
                    {
                        string regLoc = NormalizePath((string)loc);
                        if (!string.IsNullOrEmpty(regLoc) &&
                            !string.Equals(regLoc, NormalizePath(installDir), StringComparison.OrdinalIgnoreCase))
                        {
                            return;
                        }
                    }
                }
                Registry.CurrentUser.DeleteSubKeyTree(UninstallRegPath, false);
            }
            catch
            {
            }
        }

        private static void RemoveManifestedFiles(string installDir, string selfExePath)
        {
            string fullRoot = NormalizePath(installDir).TrimEnd(Path.DirectorySeparatorChar) + Path.DirectorySeparatorChar;
            string normSelf = NormalizePath(selfExePath);
            string manifestPath = Path.Combine(installDir, ManifestFileName);

            List<string> relFiles = new List<string>();
            List<string> relDirs = new List<string>();

            if (File.Exists(manifestPath))
            {
                try
                {
                    string[] lines = File.ReadAllLines(manifestPath, Encoding.UTF8);
                    for (int i = 0; i < lines.Length; i++)
                    {
                        string line = (lines[i] ?? "").Trim();
                        if (line.Length == 0 || line.StartsWith("#")) continue;
                        if (line.StartsWith("F:"))
                        {
                            relFiles.Add(line.Substring(2));
                        }
                        else if (line.StartsWith("D:"))
                        {
                            relDirs.Add(line.Substring(2));
                        }
                    }
                }
                catch
                {
                    relFiles.Clear();
                    relDirs.Clear();
                }
            }

            if (relFiles.Count > 0)
            {
                for (int i = 0; i < relFiles.Count; i++)
                {
                    string rel = relFiles[i].Replace('/', Path.DirectorySeparatorChar).TrimStart(Path.DirectorySeparatorChar);
                    if (string.IsNullOrEmpty(rel)) continue;
                    string candidate = NormalizePath(Path.Combine(installDir, rel));
                    if (!candidate.StartsWith(fullRoot, StringComparison.OrdinalIgnoreCase)) continue;
                    if (string.Equals(candidate, normSelf, StringComparison.OrdinalIgnoreCase)) continue;
                    TryDeleteFile(candidate);
                }
                TryDeleteFile(manifestPath);

                relDirs.Sort(delegate(string a, string b)
                {
                    return b.Length.CompareTo(a.Length);
                });
                for (int i = 0; i < relDirs.Count; i++)
                {
                    string rel = relDirs[i].Replace('/', Path.DirectorySeparatorChar).TrimStart(Path.DirectorySeparatorChar);
                    if (string.IsNullOrEmpty(rel)) continue;
                    string candidate = NormalizePath(Path.Combine(installDir, rel));
                    if (!candidate.StartsWith(fullRoot, StringComparison.OrdinalIgnoreCase)) continue;
                    TryDeleteDirIfEmpty(candidate);
                }
            }
            else
            {
                // Fallback when manifest is absent: delete ONLY known Silently entries, never arbitrary user files.
                for (int i = 0; i < FallbackKnownFiles.Length; i++)
                {
                    TryDeleteFile(Path.Combine(installDir, FallbackKnownFiles[i]));
                }
                for (int i = 0; i < FallbackKnownDirs.Length; i++)
                {
                    string knownDir = Path.Combine(installDir, FallbackKnownDirs[i]);
                    if (Directory.Exists(knownDir))
                    {
                        DeleteDirectoryTreeSafe(knownDir);
                    }
                }
            }
        }

        private static void DeleteDirectoryTreeSafe(string dir)
        {
            try
            {
                string[] files = Directory.GetFiles(dir);
                for (int i = 0; i < files.Length; i++)
                {
                    TryDeleteFile(files[i]);
                }
                string[] subdirs = Directory.GetDirectories(dir);
                for (int i = 0; i < subdirs.Length; i++)
                {
                    DeleteDirectoryTreeSafe(subdirs[i]);
                }
                TryDeleteDirIfEmpty(dir);
            }
            catch
            {
            }
        }

        private static void ScheduleSelfAndEmptyDirRemoval(string installDir, string exePath)
        {
            try
            {
                string normDir = NormalizePath(installDir);
                string normExe = NormalizePath(exePath);
                if (normDir.IndexOf('"') >= 0 || normExe.IndexOf('"') >= 0) return;

                ProcessStartInfo psi = new ProcessStartInfo();
                psi.FileName = "cmd.exe";
                // Pass paths via env vars so cmd.exe performs zero % or metacharacter interpretation on path contents.
                // `rmdir` without /s removes installDir ONLY if empty after Uninstall.exe is deleted.
                psi.EnvironmentVariables["SILENTLY_UNINSTALL_EXE"] = normExe;
                psi.EnvironmentVariables["SILENTLY_UNINSTALL_DIR"] = normDir;
                psi.Arguments = "/d /s /c \"cd /d \"%TEMP%\" && ping -n 3 127.0.0.1 > nul && del /f /q \"%SILENTLY_UNINSTALL_EXE%\" & rmdir \"%SILENTLY_UNINSTALL_DIR%\"\"";
                psi.UseShellExecute = false;
                psi.CreateNoWindow = true;
                psi.WindowStyle = ProcessWindowStyle.Hidden;
                psi.WorkingDirectory = Path.GetTempPath();
                Process.Start(psi);
            }
            catch
            {
            }
        }

        private static void TryDeleteFile(string path)
        {
            try
            {
                if (File.Exists(path))
                {
                    File.SetAttributes(path, FileAttributes.Normal);
                    File.Delete(path);
                }
            }
            catch
            {
            }
        }

        private static void TryDeleteDirIfEmpty(string path)
        {
            try
            {
                if (Directory.Exists(path) && Directory.GetFileSystemEntries(path).Length == 0)
                {
                    Directory.Delete(path, false);
                }
            }
            catch
            {
            }
        }
    }
}
"""


INSTALLER_CS = r"""using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Windows.Forms;
using Microsoft.Win32;

[assembly: AssemblyTitle("Silently Setup")]
[assembly: AssemblyProduct("Silently")]
[assembly: AssemblyCompany("Sediment Labs, Inc.")]
[assembly: AssemblyVersion("__SILENTLY_FILE_VERSION__")]
[assembly: AssemblyFileVersion("__SILENTLY_FILE_VERSION__")]
[assembly: AssemblyInformationalVersion("__SILENTLY_APP_VERSION__")]

namespace SilentlyInstaller
{
    static class Program
    {
        private const string PayloadResourceName = "SilentlyPayload.zip";
        private const string UninstallRegPath = @"Software\Microsoft\Windows\CurrentVersion\Uninstall\Silently";
        private const string ManifestFileName = "install_manifest.txt";
        private const string AppName = "Silently";
        internal const string AppVersion = "__SILENTLY_APP_VERSION__";
        private const string AppPublisher = "Sediment Labs, Inc.";
        private const string AppUrl = "https://silently.sh";

        [DllImport("user32.dll")]
        private static extern bool SetProcessDPIAware();

        [STAThread]
        static int Main(string[] args)
        {
            try { SetProcessDPIAware(); } catch { }
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);

            bool silent = false;
            bool createDesktop = true;
            bool desktopExplicit = false;
            bool registerApp = true;
            bool relaunch = false;
            int relaunchPort = 0;
            string customDir = null;

            if (args != null)
            {
                for (int i = 0; i < args.Length; i++)
                {
                    string raw = args[i] ?? "";
                    string low = raw.Trim().ToLowerInvariant();
                    if (low == "/s" || low == "/silent" || low == "/verysilent" || low == "--silent")
                    {
                        silent = true;
                    }
                    else if (low == "--no-register")
                    {
                        registerApp = false;
                    }
                    else if (low == "--relaunch" || low == "/relaunch")
                    {
                        relaunch = true;
                    }
                    else if (low.StartsWith("--relaunch-port="))
                    {
                        int p;
                        if (int.TryParse(TrimQuotes(raw.Substring(16)), out p) && p > 0 && p <= 65535)
                        {
                            relaunchPort = p;
                        }
                    }
                    else if (low == "--no-desktop")
                    {
                        createDesktop = false;
                        desktopExplicit = true;
                    }
                    else if (low == "--desktop")
                    {
                        createDesktop = true;
                        desktopExplicit = true;
                    }
                    else if (low.StartsWith("--dir="))
                    {
                        customDir = TrimQuotes(raw.Substring(6));
                    }
                    else if (low.StartsWith("/dir="))
                    {
                        customDir = TrimQuotes(raw.Substring(5));
                    }
                    else if (low.StartsWith("/d="))
                    {
                        customDir = TrimQuotes(raw.Substring(3));
                    }
                    else if (low == "--dir" && i + 1 < args.Length)
                    {
                        customDir = TrimQuotes(args[++i]);
                    }
                }
            }

            string rawTarget = string.IsNullOrEmpty(customDir) ? DefaultInstallDir() : customDir;

            if (silent)
            {
                try
                {
                    string targetDir = ResolveAndValidateTargetDir(rawTarget, false);
                    bool isUpgrade = Directory.Exists(targetDir) && IsExistingSilentlyInstall(targetDir);
                    bool prevDesktopExists = File.Exists(GetDesktopShortcutPath());
                    bool desktopInSilent = registerApp && (desktopExplicit ? createDesktop : (isUpgrade && prevDesktopExists));

                    InstallPayload(targetDir, desktopInSilent, registerApp, relaunch, null);
                    if (relaunch)
                    {
                        RelaunchInstalledApp(targetDir, relaunchPort);
                    }
                    return 0;
                }
                catch (Exception ex)
                {
                    Console.Error.WriteLine("Silently setup failed: " + ex.Message);
                    return 1;
                }
            }

            string uiInitialDir = rawTarget;
            try
            {
                uiInitialDir = ResolveAndValidateTargetDir(rawTarget, true);
            }
            catch
            {
                uiInitialDir = FallbackDefaultInstallDir();
            }

            bool uiIsUpgrade = Directory.Exists(uiInitialDir) && IsExistingSilentlyInstall(uiInitialDir);
            bool uiDesktopDefault = registerApp && (desktopExplicit ? createDesktop : (!uiIsUpgrade || File.Exists(GetDesktopShortcutPath())));

            using (InstallerForm form = new InstallerForm(uiInitialDir, uiDesktopDefault, registerApp, relaunch))
            {
                Application.Run(form);
                return form.InstallFailed ? 1 : 0;
            }
        }

        internal static string FallbackDefaultInstallDir()
        {
            string localAppData = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
            return Path.Combine(localAppData, "Programs", "Silently");
        }

        internal static string DefaultInstallDir()
        {
            try
            {
                using (RegistryKey key = Registry.CurrentUser.OpenSubKey(UninstallRegPath, false))
                {
                    if (key != null)
                    {
                        string existing = key.GetValue("InstallLocation") as string;
                        if (!string.IsNullOrEmpty(existing))
                        {
                            string norm = NormalizePath(existing);
                            if (!IsTreeForbidden(norm) && !IsExactForbidden(norm) && Directory.Exists(norm))
                            {
                                return norm;
                            }
                        }
                    }
                }
            }
            catch
            {
            }
            return FallbackDefaultInstallDir();
        }

        internal static string GetDesktopShortcutPath()
        {
            string desktopDir = Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory);
            return Path.Combine(desktopDir, "Silently.lnk");
        }

        internal static void RelaunchInstalledApp(string targetDir, int relaunchPort = 0)
        {
            string exe = Path.Combine(targetDir, "Silently.exe");
            if (File.Exists(exe))
            {
                ProcessStartInfo psi = new ProcessStartInfo();
                psi.FileName = exe;
                if (relaunchPort > 0 && relaunchPort != 8780)
                {
                    psi.Arguments = "--port " + relaunchPort.ToString();
                }
                psi.WorkingDirectory = targetDir;
                psi.UseShellExecute = false;
                Process.Start(psi);
            }
        }

        internal static string NormalizePath(string path)
        {
            if (string.IsNullOrEmpty(path)) return "";
            string full = Path.GetFullPath(path);
            string root = Path.GetPathRoot(full);
            if (!string.Equals(full, root, StringComparison.OrdinalIgnoreCase))
            {
                full = full.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
            }
            return full;
        }

        private static bool IsTreeForbidden(string norm)
        {
            string[] roots = new string[]
            {
                Environment.GetFolderPath(Environment.SpecialFolder.Windows),
                Environment.GetFolderPath(Environment.SpecialFolder.System),
                Environment.GetFolderPath(Environment.SpecialFolder.SystemX86),
            };
            for (int i = 0; i < roots.Length; i++)
            {
                string r = NormalizePath(roots[i]);
                if (string.IsNullOrEmpty(r)) continue;
                if (string.Equals(norm, r, StringComparison.OrdinalIgnoreCase) ||
                    norm.StartsWith(r + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase))
                {
                    return true;
                }
            }
            return false;
        }

        private static bool IsExactForbidden(string norm)
        {
            string root = Path.GetPathRoot(norm);
            if (string.Equals(norm, root, StringComparison.OrdinalIgnoreCase)) return true;

            string userProfile = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            string localAppData = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
            string oneDrive = Environment.GetEnvironmentVariable("OneDrive") ?? "";
            string downloads = string.IsNullOrEmpty(userProfile) ? "" : Path.Combine(userProfile, "Downloads");

            string[] exactRoots = new string[]
            {
                Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles),
                Environment.GetFolderPath(Environment.SpecialFolder.ProgramFilesX86),
                Environment.GetFolderPath(Environment.SpecialFolder.CommonProgramFiles),
                Environment.GetFolderPath(Environment.SpecialFolder.CommonProgramFilesX86),
                userProfile,
                Environment.GetFolderPath(Environment.SpecialFolder.Desktop),
                Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory),
                Environment.GetFolderPath(Environment.SpecialFolder.MyDocuments),
                string.IsNullOrEmpty(userProfile) ? "" : Path.Combine(userProfile, "Desktop"),
                string.IsNullOrEmpty(userProfile) ? "" : Path.Combine(userProfile, "Documents"),
                downloads,
                string.IsNullOrEmpty(userProfile) ? "" : Path.Combine(userProfile, "OneDrive"),
                string.IsNullOrEmpty(userProfile) ? "" : Path.Combine(userProfile, "OneDrive", "Desktop"),
                string.IsNullOrEmpty(userProfile) ? "" : Path.Combine(userProfile, "OneDrive", "Documents"),
                oneDrive,
                localAppData,
                string.IsNullOrEmpty(localAppData) ? "" : Path.Combine(localAppData, "Programs"),
                Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData),
                Environment.GetFolderPath(Environment.SpecialFolder.CommonApplicationData),
                Environment.GetFolderPath(Environment.SpecialFolder.Programs),
                Environment.GetFolderPath(Environment.SpecialFolder.StartMenu),
                Path.GetTempPath(),
            };

            for (int i = 0; i < exactRoots.Length; i++)
            {
                string r = NormalizePath(exactRoots[i]);
                if (!string.IsNullOrEmpty(r) && string.Equals(norm, r, StringComparison.OrdinalIgnoreCase))
                {
                    return true;
                }
            }
            return false;
        }

        internal static bool IsExistingSilentlyInstall(string dir)
        {
            return File.Exists(Path.Combine(dir, ManifestFileName)) ||
                   File.Exists(Path.Combine(dir, "Silently.exe"));
        }

        private static bool IsDirectoryEmpty(string dir)
        {
            if (!Directory.Exists(dir)) return true;
            return Directory.GetFileSystemEntries(dir).Length == 0;
        }

        internal static string ResolveAndValidateTargetDir(string rawTarget, bool allowAutoAppend)
        {
            string trimmed = TrimQuotes(rawTarget);
            if (string.IsNullOrEmpty(trimmed))
            {
                throw new InvalidOperationException("Install folder cannot be empty.");
            }
            string norm = NormalizePath(trimmed);

            if (IsTreeForbidden(norm))
            {
                throw new InvalidOperationException("Cannot install Silently inside a Windows system folder: " + norm);
            }
            if (IsExactForbidden(norm))
            {
                throw new InvalidOperationException(
                    "Cannot install directly into a system or personal root folder (" + norm + "). Choose a dedicated subfolder such as " +
                    Path.Combine(norm, "Silently") + "."
                );
            }

            if (Directory.Exists(norm) && !IsDirectoryEmpty(norm) && !IsExistingSilentlyInstall(norm))
            {
                if (allowAutoAppend && !norm.EndsWith(Path.DirectorySeparatorChar + "Silently", StringComparison.OrdinalIgnoreCase))
                {
                    string appended = NormalizePath(Path.Combine(norm, "Silently"));
                    if (Directory.Exists(appended) && !IsDirectoryEmpty(appended) && !IsExistingSilentlyInstall(appended))
                    {
                        throw new InvalidOperationException(
                            "Folder already contains unrelated files: " + appended + ". Choose an empty folder."
                        );
                    }
                    return appended;
                }
                throw new InvalidOperationException(
                    "Refusing to install into existing non-empty folder that is not a Silently installation: " + norm
                );
            }

            return norm;
        }

        private static string TrimQuotes(string val)
        {
            if (string.IsNullOrEmpty(val)) return "";
            val = val.Trim();
            if (val.Length >= 2 && val[0] == '"' && val[val.Length - 1] == '"')
            {
                return val.Substring(1, val.Length - 2);
            }
            return val;
        }

        internal delegate void ProgressCallback(int percent, string status);

        internal static void InstallPayload(string targetDir, bool createDesktopShortcut, bool registerApp, bool relaunch, ProgressCallback progress)
        {
            if (progress != null) progress(2, "Preparing install folder...");
            if (relaunch)
            {
                if (progress != null) progress(3, "Waiting for Silently to exit...");
                WaitForProcessesToExit(targetDir, 8000);
            }
            StopExistingProcesses(targetDir);
            Directory.CreateDirectory(targetDir);

            string fullRoot = NormalizePath(targetDir).TrimEnd(Path.DirectorySeparatorChar) + Path.DirectorySeparatorChar;
            string manifestPath = Path.Combine(targetDir, ManifestFileName);

            List<string> oldRelFiles = new List<string>();
            List<string> oldRelDirs = new List<string>();
            ReadExistingManifest(manifestPath, oldRelFiles, oldRelDirs);

            long totalBytes = 0;
            List<string> manifestFiles = new List<string>();
            HashSet<string> manifestFileSet = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            HashSet<string> manifestDirs = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

            using (Stream resStream = Assembly.GetExecutingAssembly().GetManifestResourceStream(PayloadResourceName))
            {
                if (resStream == null)
                {
                    throw new InvalidOperationException("Embedded application payload not found.");
                }
                using (ZipArchive archive = new ZipArchive(resStream, ZipArchiveMode.Read))
                {
                    int totalEntries = archive.Entries.Count;
                    for (int i = 0; i < totalEntries; i++)
                    {
                        ZipArchiveEntry entry = archive.Entries[i];
                        string relPath = entry.FullName.Replace('/', Path.DirectorySeparatorChar);
                        string destPath = Path.GetFullPath(Path.Combine(targetDir, relPath));

                        if (!destPath.StartsWith(fullRoot, StringComparison.OrdinalIgnoreCase) &&
                            !string.Equals(destPath.TrimEnd(Path.DirectorySeparatorChar), fullRoot.TrimEnd(Path.DirectorySeparatorChar), StringComparison.OrdinalIgnoreCase))
                        {
                            throw new InvalidOperationException("Invalid archive path: " + entry.FullName);
                        }

                        if (entry.FullName.EndsWith("/") || entry.FullName.EndsWith("\\"))
                        {
                            Directory.CreateDirectory(destPath);
                            RecordRelativeDirs(destPath, fullRoot, manifestDirs);
                        }
                        else
                        {
                            string parent = Path.GetDirectoryName(destPath);
                            if (!string.IsNullOrEmpty(parent))
                            {
                                Directory.CreateDirectory(parent);
                                RecordRelativeDirs(parent, fullRoot, manifestDirs);
                            }
                            ExtractEntryWithRetry(entry, destPath);
                            totalBytes += entry.Length;

                            string relFile = destPath.Substring(fullRoot.Length);
                            if (!string.IsNullOrEmpty(relFile) && manifestFileSet.Add(relFile))
                            {
                                manifestFiles.Add(relFile);
                            }
                        }

                        if (progress != null && totalEntries > 0 && (i % 15 == 0 || i == totalEntries - 1))
                        {
                            int pct = 5 + (int)Math.Round(80.0 * (i + 1) / totalEntries);
                            progress(pct, "Installing Silently files...");
                        }
                    }
                }
            }

            if (progress != null) progress(88, "Writing install manifest...");
            if (manifestFileSet.Add(ManifestFileName))
            {
                manifestFiles.Add(ManifestFileName);
            }
            WriteManifest(manifestPath, manifestFiles, manifestDirs);

            if (oldRelFiles.Count > 0 || oldRelDirs.Count > 0)
            {
                if (progress != null) progress(91, "Cleaning obsolete files...");
                CleanObsoleteManifestEntries(targetDir, fullRoot, oldRelFiles, oldRelDirs, manifestFileSet, manifestDirs);
            }

            string mainExe = Path.Combine(targetDir, "Silently.exe");
            string uninstallExe = Path.Combine(targetDir, "Uninstall.exe");

            if (registerApp)
            {
                if (progress != null) progress(95, "Creating shortcuts...");
                string startMenuDir = Environment.GetFolderPath(Environment.SpecialFolder.Programs);
                CreateShortcut(
                    Path.Combine(startMenuDir, "Silently.lnk"),
                    mainExe,
                    targetDir,
                    "Silently - Type by talking with your mouth closed."
                );

                if (createDesktopShortcut)
                {
                    CreateShortcut(
                        GetDesktopShortcutPath(),
                        mainExe,
                        targetDir,
                        "Silently - Type by talking with your mouth closed."
                    );
                }

                if (progress != null) progress(98, "Registering application...");
                WriteUninstallRegistry(targetDir, mainExe, uninstallExe, totalBytes);
            }

            if (progress != null) progress(100, "Silently is ready.");
        }

        private static void ReadExistingManifest(string manifestPath, List<string> relFiles, List<string> relDirs)
        {
            if (!File.Exists(manifestPath)) return;
            try
            {
                string[] lines = File.ReadAllLines(manifestPath, Encoding.UTF8);
                for (int i = 0; i < lines.Length; i++)
                {
                    string line = (lines[i] ?? "").Trim();
                    if (line.Length == 0 || line.StartsWith("#")) continue;
                    if (line.StartsWith("F:"))
                    {
                        relFiles.Add(line.Substring(2));
                    }
                    else if (line.StartsWith("D:"))
                    {
                        relDirs.Add(line.Substring(2));
                    }
                }
            }
            catch
            {
                relFiles.Clear();
                relDirs.Clear();
            }
        }

        private static void CleanObsoleteManifestEntries(
            string targetDir,
            string fullRoot,
            List<string> oldRelFiles,
            List<string> oldRelDirs,
            HashSet<string> newFileSet,
            HashSet<string> newDirSet
        )
        {
            for (int i = 0; i < oldRelFiles.Count; i++)
            {
                string rel = oldRelFiles[i].Replace('/', Path.DirectorySeparatorChar).TrimStart(Path.DirectorySeparatorChar);
                if (string.IsNullOrEmpty(rel) || newFileSet.Contains(rel)) continue;
                string candidate = NormalizePath(Path.Combine(targetDir, rel));
                if (!candidate.StartsWith(fullRoot, StringComparison.OrdinalIgnoreCase)) continue;
                try
                {
                    if (File.Exists(candidate))
                    {
                        File.SetAttributes(candidate, FileAttributes.Normal);
                        File.Delete(candidate);
                    }
                }
                catch
                {
                }
            }

            // Clean stale __pycache__ directories inside manifested dirs only (never unrelated folders).
            HashSet<string> allKnownDirs = new HashSet<string>(newDirSet, StringComparer.OrdinalIgnoreCase);
            for (int i = 0; i < oldRelDirs.Count; i++)
            {
                allKnownDirs.Add(oldRelDirs[i].Replace('/', Path.DirectorySeparatorChar).TrimStart(Path.DirectorySeparatorChar));
            }
            foreach (string relDir in allKnownDirs)
            {
                if (string.IsNullOrEmpty(relDir)) continue;
                string parentPath = NormalizePath(Path.Combine(targetDir, relDir));
                if (!parentPath.StartsWith(fullRoot, StringComparison.OrdinalIgnoreCase)) continue;
                string pycache = Path.Combine(parentPath, "__pycache__");
                if (Directory.Exists(pycache))
                {
                    try { Directory.Delete(pycache, true); } catch { }
                }
            }

            oldRelDirs.Sort(delegate(string a, string b)
            {
                return b.Length.CompareTo(a.Length);
            });
            for (int i = 0; i < oldRelDirs.Count; i++)
            {
                string rel = oldRelDirs[i].Replace('/', Path.DirectorySeparatorChar).TrimStart(Path.DirectorySeparatorChar);
                if (string.IsNullOrEmpty(rel) || newDirSet.Contains(rel)) continue;
                string candidate = NormalizePath(Path.Combine(targetDir, rel));
                if (!candidate.StartsWith(fullRoot, StringComparison.OrdinalIgnoreCase)) continue;
                try
                {
                    if (Directory.Exists(candidate) && Directory.GetFileSystemEntries(candidate).Length == 0)
                    {
                        Directory.Delete(candidate, false);
                    }
                }
                catch
                {
                }
            }
        }

        private static void ExtractEntryWithRetry(ZipArchiveEntry entry, string destPath)
        {
            const int maxAttempts = 5;
            for (int attempt = 0; attempt < maxAttempts; attempt++)
            {
                try
                {
                    if (File.Exists(destPath))
                    {
                        FileAttributes attrs = File.GetAttributes(destPath);
                        if ((attrs & FileAttributes.ReadOnly) != 0)
                        {
                            File.SetAttributes(destPath, attrs & ~FileAttributes.ReadOnly);
                        }
                    }
                    using (Stream src = entry.Open())
                    using (FileStream dst = new FileStream(destPath, FileMode.Create, FileAccess.Write, FileShare.None))
                    {
                        src.CopyTo(dst);
                    }
                    return;
                }
                catch (IOException)
                {
                    if (attempt == maxAttempts - 1) throw;
                    Thread.Sleep(250);
                }
                catch (UnauthorizedAccessException)
                {
                    if (attempt == maxAttempts - 1) throw;
                    Thread.Sleep(250);
                }
            }
        }

        private static bool AnyProcessInDir(string fullRoot, int selfPid)
        {
            Process[] procs = Process.GetProcesses();
            bool found = false;
            for (int i = 0; i < procs.Length; i++)
            {
                Process p = procs[i];
                try
                {
                    if (p.Id == selfPid) continue;
                    string mod = p.MainModule != null ? p.MainModule.FileName : null;
                    if (!string.IsNullOrEmpty(mod) && Path.GetFullPath(mod).StartsWith(fullRoot, StringComparison.OrdinalIgnoreCase))
                    {
                        found = true;
                        break;
                    }
                }
                catch
                {
                }
                finally
                {
                    p.Dispose();
                }
            }
            return found;
        }

        private static void WaitForProcessesToExit(string targetDir, int timeoutMs)
        {
            if (!Directory.Exists(targetDir)) return;
            int selfPid = Process.GetCurrentProcess().Id;
            string fullRoot = NormalizePath(targetDir).TrimEnd(Path.DirectorySeparatorChar) + Path.DirectorySeparatorChar;
            Stopwatch sw = Stopwatch.StartNew();
            while (sw.ElapsedMilliseconds < timeoutMs)
            {
                if (!AnyProcessInDir(fullRoot, selfPid))
                {
                    return;
                }
                Thread.Sleep(200);
            }
        }

        private static void RecordRelativeDirs(string dirPath, string fullRoot, HashSet<string> manifestDirs)
        {
            string normDir = NormalizePath(dirPath);
            string rootTrimmed = fullRoot.TrimEnd(Path.DirectorySeparatorChar);
            while (normDir.Length > rootTrimmed.Length && normDir.StartsWith(fullRoot, StringComparison.OrdinalIgnoreCase))
            {
                string rel = normDir.Substring(fullRoot.Length);
                if (!string.IsNullOrEmpty(rel))
                {
                    manifestDirs.Add(rel);
                }
                string parent = Path.GetDirectoryName(normDir);
                if (string.IsNullOrEmpty(parent) || string.Equals(parent, normDir, StringComparison.OrdinalIgnoreCase))
                {
                    break;
                }
                normDir = parent;
            }
        }

        private static void WriteManifest(string manifestPath, List<string> files, HashSet<string> dirs)
        {
            List<string> lines = new List<string>();
            lines.Add("# Silently install manifest v1");
            for (int i = 0; i < files.Count; i++)
            {
                lines.Add("F:" + files[i]);
            }
            List<string> sortedDirs = new List<string>(dirs);
            sortedDirs.Sort(delegate(string a, string b)
            {
                return b.Length.CompareTo(a.Length);
            });
            for (int i = 0; i < sortedDirs.Count; i++)
            {
                lines.Add("D:" + sortedDirs[i]);
            }
            File.WriteAllLines(manifestPath, lines.ToArray(), new UTF8Encoding(false));
        }

        private static void StopExistingProcesses(string targetDir)
        {
            if (!Directory.Exists(targetDir)) return;
            int selfPid = Process.GetCurrentProcess().Id;
            string fullRoot = NormalizePath(targetDir).TrimEnd(Path.DirectorySeparatorChar) + Path.DirectorySeparatorChar;
            bool killedAny = false;
            Process[] procs = Process.GetProcesses();
            for (int i = 0; i < procs.Length; i++)
            {
                Process p = procs[i];
                try
                {
                    if (p.Id == selfPid) continue;
                    string mod = p.MainModule != null ? p.MainModule.FileName : null;
                    if (!string.IsNullOrEmpty(mod) && Path.GetFullPath(mod).StartsWith(fullRoot, StringComparison.OrdinalIgnoreCase))
                    {
                        p.Kill();
                        p.WaitForExit(3000);
                        killedAny = true;
                    }
                }
                catch
                {
                }
                finally
                {
                    p.Dispose();
                }
            }
            if (killedAny)
            {
                Thread.Sleep(250);
            }
        }

        private static void CreateShortcut(string shortcutPath, string targetExe, string workDir, string description)
        {
            string parent = Path.GetDirectoryName(shortcutPath);
            if (!string.IsNullOrEmpty(parent)) Directory.CreateDirectory(parent);

            Type shellType = Type.GetTypeFromProgID("WScript.Shell");
            if (shellType == null) return;
            object shell = Activator.CreateInstance(shellType);
            try
            {
                object shortcut = shellType.InvokeMember(
                    "CreateShortcut",
                    BindingFlags.InvokeMethod,
                    null,
                    shell,
                    new object[] { shortcutPath }
                );
                Type scType = shortcut.GetType();
                scType.InvokeMember("TargetPath", BindingFlags.SetProperty, null, shortcut, new object[] { targetExe });
                scType.InvokeMember("WorkingDirectory", BindingFlags.SetProperty, null, shortcut, new object[] { workDir });
                scType.InvokeMember("IconLocation", BindingFlags.SetProperty, null, shortcut, new object[] { targetExe + ",0" });
                scType.InvokeMember("Description", BindingFlags.SetProperty, null, shortcut, new object[] { description });
                scType.InvokeMember("Save", BindingFlags.InvokeMethod, null, shortcut, null);
            }
            finally
            {
                if (Marshal.IsComObject(shell)) Marshal.ReleaseComObject(shell);
            }
        }

        private static void WriteUninstallRegistry(string targetDir, string mainExe, string uninstallExe, long totalBytes)
        {
            using (RegistryKey key = Registry.CurrentUser.CreateSubKey(UninstallRegPath))
            {
                if (key == null) return;
                key.SetValue("DisplayName", AppName, RegistryValueKind.String);
                key.SetValue("DisplayVersion", AppVersion, RegistryValueKind.String);
                key.SetValue("Publisher", AppPublisher, RegistryValueKind.String);
                key.SetValue("URLInfoAbout", AppUrl, RegistryValueKind.String);
                key.SetValue("InstallLocation", targetDir, RegistryValueKind.String);
                key.SetValue("DisplayIcon", mainExe, RegistryValueKind.String);
                key.SetValue("UninstallString", "\"" + uninstallExe + "\"", RegistryValueKind.String);
                key.SetValue("QuietUninstallString", "\"" + uninstallExe + "\" /S", RegistryValueKind.String);
                key.SetValue("NoModify", 1, RegistryValueKind.DWord);
                key.SetValue("NoRepair", 1, RegistryValueKind.DWord);
                int kb = (int)Math.Max(1, totalBytes / 1024);
                key.SetValue("EstimatedSize", kb, RegistryValueKind.DWord);
            }
        }
    }

    sealed class InstallerForm : Form
    {
        private readonly Color InkDark = Color.FromArgb(12, 12, 14);
        private readonly Color InkSecondary = Color.FromArgb(59, 62, 68);
        private readonly Color InkSoft = Color.FromArgb(104, 108, 115);
        private readonly Color AccentBlue = Color.FromArgb(31, 79, 255);
        private readonly Color SurfaceLight = Color.FromArgb(244, 245, 247);
        private readonly Color HairlineGray = Color.FromArgb(226, 228, 232);

        private readonly float dpiScale;
        private readonly bool registerApp;
        private readonly bool autoRelaunch;

        private TextBox pathBox;
        private Button browseButton;
        private CheckBox desktopCheck;
        private ProgressBar progressBar;
        private Label statusLabel;
        private Button primaryButton;
        private Button secondaryButton;

        private bool installing;
        private bool completed;
        public bool InstallFailed { get; private set; }

        public InstallerForm(string initialDir, bool createDesktop, bool registerApp, bool relaunch)
        {
            this.registerApp = registerApp;
            this.autoRelaunch = relaunch;
            this.AutoScaleMode = AutoScaleMode.None;
            using (Graphics g = this.CreateGraphics())
            {
                this.dpiScale = Math.Max(1.0f, g.DpiX / 96f);
            }

            Text = "Install Silently v" + Program.AppVersion;
            ClientSize = SZ(540, 384);
            FormBorderStyle = FormBorderStyle.FixedDialog;
            MaximizeBox = false;
            StartPosition = FormStartPosition.CenterScreen;
            BackColor = Color.White;
            Font = new Font("Segoe UI", 9.5f, FontStyle.Regular);

            try
            {
                Icon exeIcon = Icon.ExtractAssociatedIcon(Assembly.GetExecutingAssembly().Location);
                if (exeIcon != null) Icon = exeIcon;
            }
            catch
            {
            }

            BuildUi(initialDir, createDesktop);
        }

        private int S(int px)
        {
            return (int)Math.Round(px * dpiScale);
        }

        private Point P(int x, int y)
        {
            return new Point(S(x), S(y));
        }

        private Size SZ(int w, int h)
        {
            return new Size(S(w), S(h));
        }

        private void BuildUi(string initialDir, bool createDesktop)
        {
            Panel header = new Panel();
            header.Location = P(0, 0);
            header.Size = SZ(540, 88);
            header.BackColor = InkDark;
            header.Padding = new Padding(S(26), S(14), S(26), S(14));

            Label title = new Label();
            title.Text = "Silently";
            title.ForeColor = Color.White;
            title.Font = new Font("Segoe UI", 18f, FontStyle.Bold);
            title.AutoSize = true;
            title.Location = P(26, 14);

            Label subtitle = new Label();
            subtitle.Text = "v" + Program.AppVersion + "  -  Type by talking with your mouth closed.";
            subtitle.ForeColor = Color.FromArgb(154, 158, 166);
            subtitle.Font = new Font("Segoe UI", 9.5f, FontStyle.Regular);
            subtitle.AutoSize = true;
            subtitle.Location = P(28, 52);

            header.Controls.Add(title);
            header.Controls.Add(subtitle);
            Controls.Add(header);

            Label desc = new Label();
            desc.Text = "Installs the Silently desktop app (system tray controls, voice setup, typing into any app, and normal wireless mic mode) for your Windows user account.";
            desc.ForeColor = InkSecondary;
            desc.Location = P(26, 104);
            desc.Size = SZ(488, 48);
            Controls.Add(desc);

            Label pathLabel = new Label();
            pathLabel.Text = "Install folder";
            pathLabel.ForeColor = InkSoft;
            pathLabel.Font = new Font("Segoe UI", 8.5f, FontStyle.Bold);
            pathLabel.AutoSize = true;
            pathLabel.Location = P(26, 160);
            Controls.Add(pathLabel);

            pathBox = new TextBox();
            pathBox.Text = initialDir;
            pathBox.Location = P(26, 184);
            pathBox.Size = SZ(390, 28);
            pathBox.BackColor = SurfaceLight;
            pathBox.ForeColor = InkDark;
            pathBox.BorderStyle = BorderStyle.FixedSingle;
            Controls.Add(pathBox);

            browseButton = new Button();
            browseButton.Text = "Browse...";
            browseButton.Location = P(424, 182);
            browseButton.Size = SZ(90, 30);
            browseButton.FlatStyle = FlatStyle.Flat;
            browseButton.FlatAppearance.BorderColor = HairlineGray;
            browseButton.BackColor = Color.White;
            browseButton.ForeColor = InkDark;
            browseButton.Cursor = Cursors.Hand;
            browseButton.Click += OnBrowse;
            Controls.Add(browseButton);

            desktopCheck = new CheckBox();
            desktopCheck.Text = "Create desktop shortcut";
            desktopCheck.Checked = createDesktop;
            desktopCheck.Enabled = registerApp;
            desktopCheck.AutoSize = true;
            desktopCheck.ForeColor = InkDark;
            desktopCheck.Location = P(26, 224);
            Controls.Add(desktopCheck);

            progressBar = new ProgressBar();
            progressBar.Location = P(26, 258);
            progressBar.Size = SZ(488, 14);
            progressBar.Style = ProgressBarStyle.Continuous;
            progressBar.Minimum = 0;
            progressBar.Maximum = 100;
            progressBar.Visible = false;
            Controls.Add(progressBar);

            statusLabel = new Label();
            statusLabel.Text = "";
            statusLabel.ForeColor = InkSoft;
            statusLabel.AutoSize = false;
            statusLabel.AutoEllipsis = true;
            statusLabel.Location = P(26, 280);
            statusLabel.Size = SZ(488, 24);
            Controls.Add(statusLabel);

            Panel divider = new Panel();
            divider.BackColor = HairlineGray;
            divider.Location = P(0, 316);
            divider.Size = SZ(540, 1);
            Controls.Add(divider);

            Panel footer = new Panel();
            footer.BackColor = SurfaceLight;
            footer.Location = P(0, 317);
            footer.Size = SZ(540, 67);

            primaryButton = new Button();
            primaryButton.Text = "Install Silently";
            primaryButton.Size = SZ(160, 38);
            primaryButton.Location = P(254, 14);
            primaryButton.FlatStyle = FlatStyle.Flat;
            primaryButton.FlatAppearance.BorderSize = 0;
            primaryButton.BackColor = InkDark;
            primaryButton.ForeColor = Color.White;
            primaryButton.Font = new Font("Segoe UI", 9.5f, FontStyle.Bold);
            primaryButton.Cursor = Cursors.Hand;
            primaryButton.MouseEnter += delegate { if (primaryButton.Enabled) primaryButton.BackColor = AccentBlue; };
            primaryButton.MouseLeave += delegate { if (primaryButton.Enabled) primaryButton.BackColor = InkDark; };
            primaryButton.Click += OnPrimaryClick;

            secondaryButton = new Button();
            secondaryButton.Text = "Cancel";
            secondaryButton.Size = SZ(90, 38);
            secondaryButton.Location = P(424, 14);
            secondaryButton.FlatStyle = FlatStyle.Flat;
            secondaryButton.FlatAppearance.BorderColor = HairlineGray;
            secondaryButton.BackColor = Color.White;
            secondaryButton.ForeColor = InkDark;
            secondaryButton.Cursor = Cursors.Hand;
            secondaryButton.Click += OnSecondaryClick;

            footer.Controls.Add(primaryButton);
            footer.Controls.Add(secondaryButton);
            Controls.Add(footer);

            AcceptButton = primaryButton;
            CancelButton = secondaryButton;
        }

        private void OnBrowse(object sender, EventArgs e)
        {
            using (FolderBrowserDialog dlg = new FolderBrowserDialog())
            {
                dlg.Description = "Choose install folder for Silently";
                dlg.SelectedPath = pathBox.Text;
                if (dlg.ShowDialog(this) == DialogResult.OK && !string.IsNullOrEmpty(dlg.SelectedPath))
                {
                    string selected = dlg.SelectedPath.Trim();
                    if (!selected.TrimEnd('\\').EndsWith("Silently", StringComparison.OrdinalIgnoreCase))
                    {
                        selected = Path.Combine(selected, "Silently");
                    }
                    pathBox.Text = selected;
                }
            }
        }

        private void OnSecondaryClick(object sender, EventArgs e)
        {
            if (installing) return;
            Close();
        }

        private void OnPrimaryClick(object sender, EventArgs e)
        {
            if (installing) return;
            if (completed)
            {
                LaunchInstalledApp();
                Close();
                return;
            }

            string rawTarget = (pathBox.Text ?? "").Trim();
            if (string.IsNullOrEmpty(rawTarget))
            {
                rawTarget = Program.DefaultInstallDir();
            }

            string targetDir;
            try
            {
                targetDir = Program.ResolveAndValidateTargetDir(rawTarget, true);
                pathBox.Text = targetDir;
            }
            catch (Exception ex)
            {
                statusLabel.ForeColor = Color.FromArgb(185, 28, 28);
                statusLabel.Text = ex.Message;
                MessageBox.Show(this, ex.Message, "Invalid Install Folder", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                return;
            }

            bool makeDesktop = registerApp && desktopCheck.Checked;

            installing = true;
            InstallFailed = false;
            pathBox.Enabled = false;
            browseButton.Enabled = false;
            desktopCheck.Enabled = false;
            primaryButton.Enabled = false;
            secondaryButton.Enabled = false;
            progressBar.Value = 0;
            progressBar.Visible = true;
            statusLabel.ForeColor = InkSoft;
            statusLabel.Text = "Starting installation...";

            Thread worker = new Thread(delegate()
            {
                try
                {
                    Program.InstallPayload(targetDir, makeDesktop, registerApp, autoRelaunch, delegate(int pct, string msg)
                    {
                        if (!IsHandleCreated) return;
                        BeginInvoke((MethodInvoker)delegate
                        {
                            progressBar.Value = Math.Max(0, Math.Min(100, pct));
                            statusLabel.Text = msg;
                        });
                    });

                    if (IsHandleCreated)
                    {
                        BeginInvoke((MethodInvoker)delegate
                        {
                            installing = false;
                            completed = true;
                            progressBar.Value = 100;
                            statusLabel.ForeColor = InkDark;
                            statusLabel.Text = "Installed to " + targetDir;
                            primaryButton.Text = "Launch Silently";
                            primaryButton.Enabled = true;
                            primaryButton.BackColor = InkDark;
                            secondaryButton.Text = "Close";
                            secondaryButton.Enabled = true;
                            if (autoRelaunch)
                            {
                                LaunchInstalledApp();
                                Close();
                            }
                        });
                    }
                }
                catch (Exception ex)
                {
                    InstallFailed = true;
                    if (IsHandleCreated)
                    {
                        BeginInvoke((MethodInvoker)delegate
                        {
                            installing = false;
                            pathBox.Enabled = true;
                            browseButton.Enabled = true;
                            desktopCheck.Enabled = registerApp;
                            primaryButton.Enabled = true;
                            primaryButton.BackColor = InkDark;
                            secondaryButton.Enabled = true;
                            statusLabel.ForeColor = Color.FromArgb(185, 28, 28);
                            statusLabel.Text = "Install error: " + ex.Message;
                            MessageBox.Show(this, ex.Message, "Silently Setup Error", MessageBoxButtons.OK, MessageBoxIcon.Error);
                        });
                    }
                }
            });
            worker.IsBackground = true;
            worker.Start();
        }

        private void LaunchInstalledApp()
        {
            try
            {
                string targetDir = Path.GetFullPath((pathBox.Text ?? "").Trim());
                Program.RelaunchInstalledApp(targetDir);
            }
            catch (Exception ex)
            {
                MessageBox.Show(this, "Installed successfully, but could not launch Silently: " + ex.Message, "Silently", MessageBoxButtons.OK, MessageBoxIcon.Warning);
            }
        }
    }
}
"""


def render_cs_sources(app_version: str) -> tuple[str, str, str]:
    """Stamp `app_version` and numeric 4-part assembly version into the C# sources."""
    file_version = numeric_assembly_version(app_version)
    out = []
    for template in (LAUNCHER_CS, UNINSTALL_CS, INSTALLER_CS):
        out.append(
            template.replace("__SILENTLY_APP_VERSION__", app_version).replace(
                "__SILENTLY_FILE_VERSION__", file_version
            )
        )
    return out[0], out[1], out[2]


def find_csc() -> Path:
    for candidate in CSC_CANDIDATES:
        if candidate.exists():
            return candidate
    which = shutil.which("csc.exe") or shutil.which("csc")
    if which:
        return Path(which)
    raise FileNotFoundError(
        "Could not find .NET Framework csc.exe (expected under C:\\Windows\\Microsoft.NET\\Framework64\\v4.0.30319\\csc.exe)."
    )


def find_python_base() -> Path:
    env_override = os.environ.get("SILENTLY_PYTHON_BASE")
    candidates = [
        Path(env_override) if env_override else None,
        Path(sys.base_prefix),
        PYTHON_BASE_FALLBACK,
    ]
    for cand in candidates:
        if cand and (cand / "python311.dll").exists() and (cand / "pythonw.exe").exists():
            return cand
    for cand in candidates:
        if cand and (cand / "python.exe").exists() and (cand / "Lib").exists():
            return cand
    raise FileNotFoundError("Could not locate base Python 3.11 runtime (python311.dll, pythonw.exe, Lib, DLLs, tcl).")


def find_site_packages(repo_root: Path) -> Path:
    venv_sp = repo_root / ".venv" / "Lib" / "site-packages"
    if venv_sp.is_dir():
        return venv_sp
    for entry in sys.path:
        p = Path(entry)
        if p.name == "site-packages" and p.is_dir():
            return p
    raise FileNotFoundError(f"Could not locate site-packages directory (expected {venv_sp}).")


def copy_tree_filtered(
    src: Path,
    dst: Path,
    *,
    exclude_names: set[str] | None = None,
    exclude_exts: set[str] | None = None,
    skip_subpaths: set[str] | None = None,
) -> None:
    exclude_names = exclude_names or set()
    exclude_exts = exclude_exts or set()
    skip_subpaths = {s.replace("\\", "/").strip("/") for s in (skip_subpaths or set())}

    if not src.exists():
        return

    for root, dirs, files in os.walk(src):
        rel = Path(root).relative_to(src)
        rel_posix = rel.as_posix() if rel != Path(".") else ""

        kept_dirs = []
        for d in dirs:
            if d in exclude_names:
                continue
            sub_posix = f"{rel_posix}/{d}" if rel_posix else d
            if sub_posix in skip_subpaths:
                continue
            kept_dirs.append(d)
        dirs[:] = kept_dirs

        target_dir = dst / rel
        target_dir.mkdir(parents=True, exist_ok=True)
        for f in files:
            if f in exclude_names:
                continue
            ext = Path(f).suffix.lower()
            if ext in exclude_exts:
                continue
            shutil.copy2(Path(root) / f, target_dir / f)


def matches_any(name: str, patterns: list[str]) -> bool:
    for pat in patterns:
        if fnmatch.fnmatch(name, pat) or fnmatch.fnmatch(name.lower(), pat.lower()):
            return True
    return False


def _is_debug_dll(lower_name: str) -> bool:
    return (
        lower_name.endswith("_d.dll")
        or (lower_name.startswith(("vcruntime140", "msvcp140")) and lower_name.endswith("d.dll"))
    )


def assemble_runtime(repo_root: Path, app_dir: Path, python_base: Path, site_packages: Path) -> None:
    runtime_dir = app_dir / "runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/5] Copying base Python runtime from {python_base}...")
    for item in python_base.iterdir():
        if not item.is_file():
            continue
        name = item.name.lower()
        if _is_debug_dll(name):
            continue
        if (
            name in {"python.exe", "pythonw.exe", "python3.dll", "license.txt"}
            or fnmatch.fnmatch(name, "python3*.dll")
            or fnmatch.fnmatch(name, "vcruntime140*.dll")
            or fnmatch.fnmatch(name, "msvcp140*.dll")
        ):
            shutil.copy2(item, runtime_dir / item.name)

    sys32 = Path(os.environ.get("SystemRoot") or r"C:\Windows") / "System32"
    if sys32.is_dir():
        for dll_name in SYSTEM32_VC_DLLS:
            dst_dll = runtime_dir / dll_name
            src_dll = sys32 / dll_name
            if not dst_dll.exists() and src_dll.is_file() and not _is_debug_dll(dll_name.lower()):
                shutil.copy2(src_dll, dst_dll)

    dlls_src = python_base / "DLLs"
    dlls_dst = runtime_dir / "DLLs"
    dlls_dst.mkdir(parents=True, exist_ok=True)
    for item in dlls_src.iterdir():
        if not item.is_file():
            continue
        low = item.name.lower()
        if (
            low.startswith("_test")
            or low.endswith("_test.pyd")
            or _is_debug_dll(low)
            or low.endswith(".ico")
            or low.endswith(".cat")
            or low.endswith(".pdb")
        ):
            continue
        shutil.copy2(item, dlls_dst / item.name)

    tcl_src = python_base / "tcl"
    tcl_dst = runtime_dir / "tcl"
    if tcl_src.is_dir():
        tcl_dst.mkdir(parents=True, exist_ok=True)
        for item in tcl_src.iterdir():
            if item.is_dir() and item.name in TCL_KEEP_DIRS:
                copy_tree_filtered(
                    item,
                    tcl_dst / item.name,
                    exclude_names={"__pycache__", "demos"},
                    exclude_exts={".lib", ".sh"},
                )

    print("[2/5] Copying Python standard library & Cloud runtime packages...")
    lib_src = python_base / "Lib"
    lib_dst = runtime_dir / "Lib"
    copy_tree_filtered(
        lib_src,
        lib_dst,
        exclude_names=STDLIB_EXCLUDES,
        exclude_exts={".pyc", ".pyo"},
        skip_subpaths={"tkinter/test"},
    )

    sp_dst = lib_dst / "site-packages"
    sp_dst.mkdir(parents=True, exist_ok=True)
    copied_pkgs: list[str] = []
    for item in sorted(site_packages.iterdir(), key=lambda p: p.name.lower()):
        if not matches_any(item.name, SITE_PACKAGE_PATTERNS):
            continue
        if item.name == "__pycache__" or item.suffix.lower() in {".whl", ".pyc", ".pyo"}:
            continue
        copied_pkgs.append(item.name)
        if item.is_dir():
            copy_tree_filtered(
                item,
                sp_dst / item.name,
                exclude_names={"__pycache__"},
                exclude_exts={".pyc", ".pyo", ".whl"},
            )
        elif item.is_file():
            shutil.copy2(item, sp_dst / item.name)

    print(f"      Bundled {len(copied_pkgs)} site-packages entries.")

    print("[3/5] Copying Silently source, prompts, and assets...")
    copy_tree_filtered(
        repo_root / "silently",
        app_dir / "silently",
        exclude_names={"__pycache__"},
        exclude_exts={".pyc", ".pyo"},
    )
    copy_tree_filtered(
        repo_root / "prompts",
        app_dir / "prompts",
        exclude_names={"__pycache__"},
    )
    copy_tree_filtered(
        repo_root / "assets",
        app_dir / "assets",
        exclude_names={"__pycache__"},
    )


def compile_cs(
    csc: Path,
    source_code: str,
    source_path: Path,
    out_exe: Path,
    *,
    references: list[str] | None = None,
    icon: Path | None = None,
    resources: list[str] | None = None,
) -> None:
    source_path.parent.mkdir(parents=True, exist_ok=True)
    source_path.write_text(source_code, encoding="utf-8")

    cmd = [
        str(csc),
        "/nologo",
        "/target:winexe",
        "/optimize+",
        "/platform:x64",
        f"/out:{out_exe}",
    ]
    for ref in (references or []):
        cmd.append(f"/r:{ref}")
    for res in (resources or []):
        cmd.append(f"/resource:{res}")
    if icon and icon.is_file():
        cmd.append(f"/win32icon:{icon}")
    cmd.append(str(source_path))

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"csc.exe failed compiling {source_path.name} (exit {proc.returncode}):\n"
            f"{proc.stdout}\n{proc.stderr}"
        )


def build_zip_payload(app_dir: Path, zip_path: Path) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for root, _, files in os.walk(app_dir):
            for fname in files:
                full = Path(root) / fname
                arcname = full.relative_to(app_dir).as_posix()
                zf.write(full, arcname)


def dir_size_mb(path: Path) -> float:
    total = 0
    for root, _, files in os.walk(path):
        for fname in files:
            total += (Path(root) / fname).stat().st_size
    return total / (1024 * 1024)


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    shell_py = repo_root / "silently" / "desktop" / "shell.py"
    if not shell_py.is_file():
        raise FileNotFoundError(
            f"Desktop shell entry script not found: {shell_py}. "
            "Ensure silently/desktop/shell.py exists before building."
        )

    app_version = read_app_version(repo_root)
    launcher_cs, uninstall_cs, installer_cs = render_cs_sources(app_version)

    csc = find_csc()
    python_base = find_python_base()
    site_packages = find_site_packages(repo_root)

    dist_dir = repo_root / "dist"
    app_dir = dist_dir / APP_NAME
    build_dir = repo_root / "build" / "standalone-win"
    setup_exe = dist_dir / "Silently-Setup.exe"
    icon_path = repo_root / "assets" / "silently.ico"

    if app_dir.exists():
        shutil.rmtree(app_dir)
    if setup_exe.exists():
        setup_exe.unlink()
    if build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)

    print(f"Building Silently v{app_version}...")
    assemble_runtime(repo_root, app_dir, python_base, site_packages)

    print("[4/5] Compiling native Silently.exe & Uninstall.exe via csc.exe...")
    compile_cs(
        csc,
        launcher_cs,
        build_dir / "SilentlyLauncher.cs",
        app_dir / "Silently.exe",
        references=["System.Windows.Forms.dll"],
        icon=icon_path,
    )
    compile_cs(
        csc,
        uninstall_cs,
        build_dir / "SilentlyUninstall.cs",
        app_dir / "Uninstall.exe",
        references=["System.Windows.Forms.dll", "System.Drawing.dll"],
        icon=icon_path,
    )

    print("[5/5] Packing payload and compiling Silently-Setup.exe...")
    payload_zip = build_dir / "SilentlyPayload.zip"
    build_zip_payload(app_dir, payload_zip)
    compile_cs(
        csc,
        installer_cs,
        build_dir / "SilentlyInstaller.cs",
        setup_exe,
        references=[
            "System.Windows.Forms.dll",
            "System.Drawing.dll",
            "System.IO.Compression.dll",
            "System.IO.Compression.FileSystem.dll",
        ],
        icon=icon_path,
        resources=[f"{payload_zip},SilentlyPayload.zip"],
    )

    app_mb = dir_size_mb(app_dir)
    setup_mb = setup_exe.stat().st_size / (1024 * 1024)
    print(f"Done! Built {app_dir} ({app_mb:.1f} MB) and {setup_exe} ({setup_mb:.1f} MB) [v{app_version}].")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
