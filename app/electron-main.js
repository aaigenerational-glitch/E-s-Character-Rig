/* Optional Electron shell: spawns the local Python server and hosts
   the same Studio UI. The browser version (python app/server.py) is
   identical and needs no Electron. */
const { app, BrowserWindow } = require("electron");
const { spawn } = require("child_process");
const path = require("path");

const PORT = 8765;
let server = null;

function pythonCmd() {
  return process.platform === "win32" ? "py" : "python3";
}

app.whenReady().then(() => {
  const args = process.platform === "win32"
    ? ["-3", path.join(__dirname, "server.py"),
       "--port", String(PORT), "--no-browser"]
    : [path.join(__dirname, "server.py"),
       "--port", String(PORT), "--no-browser"];
  server = spawn(pythonCmd(), args, { stdio: "inherit" });
  const win = new BrowserWindow({
    width: 1500, height: 950, backgroundColor: "#0b0e14",
    title: "E's Char Rig — Studio",
    webPreferences: { contextIsolation: true },
  });
  // give the server a moment to bind, then load (retry once)
  const url = "http://127.0.0.1:" + PORT + "/";
  setTimeout(() => win.loadURL(url).catch(() =>
    setTimeout(() => win.loadURL(url), 1200)), 700);
});

app.on("window-all-closed", () => {
  if (server) server.kill();
  app.quit();
});
