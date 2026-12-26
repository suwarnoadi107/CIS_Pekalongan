"""
Error Handling and HTML Error Page Rendering Module for AWQM NOWCAST.

This module provides structured exception handling, error logging, and dynamic HTML error page
generation with modern dark mode visual aesthetics, glassmorphism UI, interactive stack trace
inspectors, and an embedded web server to display error diagnostics to users when issues occur.
"""

import os
import sys
import time
import json
import traceback
import datetime
import http.server
import socketserver
import threading
import webbrowser


def generate_html_error_page(
    error_title: str,
    error_message: str,
    pipeline_step: str = "Pipeline Execution",
    station_info: str = "N/A",
    variable_info: str = "N/A",
    stack_trace: str = None,
    output_path: str = "error_page.html"
) -> str:
    """
    Generate a standalone, beautifully styled HTML error page summarizing a pipeline failure.

    This function compiles runtime diagnostic metadata (exception title, message, pipeline stage, station,
    parameter, execution timestamp, and Python traceback) into an HTML template featuring dark mode aesthetics,
    glassmorphism UI elements, copy-to-clipboard functionality, and JSON diagnostic log export.

    Args:
        error_title (str): Brief title or category of the encountered error (e.g., 'ValueError', 'KeyError').
        error_message (str): Detailed description or exception message string.
        pipeline_step (str, optional): Name of the pipeline stage where the error occurred. Defaults to "Pipeline Execution".
        station_info (str, optional): Target monitoring station name (e.g., 'AWQ1'). Defaults to "N/A".
        variable_info (str, optional): Target water quality variable (e.g., 'DO (mg/L)'). Defaults to "N/A".
        stack_trace (str, optional): Full Python formatted traceback string. If None, indicates no trace available.
        output_path (str, optional): Target HTML file path to write. Defaults to 'error_page.html'.

    Returns:
        str: Absolute file path to the generated HTML error page on disk.

    Raises:
        IOError: If writing the output HTML file to disk fails due to permission or path errors.
    """
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S WIB")
    trace_content = stack_trace if stack_trace else "No stack trace available."

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AWQM NOWCAST - Pipeline Error</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Fira+Code:wght@400;500;600&family=Outfit:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    <style>
        :root {{
            --bg-deep: #090d16;
            --bg-card: rgba(18, 26, 43, 0.75);
            --bg-card-border: rgba(255, 99, 132, 0.18);
            --text-primary: #f8fafc;
            --text-secondary: #94a3b8;
            --text-muted: #64748b;
            --accent-red: #ff4757;
            --accent-red-glow: rgba(255, 71, 87, 0.25);
            --accent-orange: #ffa502;
            --accent-blue: #2e86de;
            --code-bg: #060911;
            --code-text: #e2e8f0;
        }}

        * {{
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }}

        body {{
            font-family: 'Outfit', sans-serif;
            background-color: var(--bg-deep);
            background-image: 
                radial-gradient(circle at 15% 15%, rgba(255, 71, 87, 0.08) 0%, transparent 40%),
                radial-gradient(circle at 85% 85%, rgba(46, 134, 222, 0.08) 0%, transparent 40%);
            color: var(--text-primary);
            min-height: 100vh;
            display: flex;
            justify-content: center;
            align-items: center;
            padding: 2rem 1rem;
        }}

        .container {{
            width: 100%;
            max-width: 960px;
            background: var(--bg-card);
            backdrop-filter: blur(20px);
            -webkit-backdrop-filter: blur(20px);
            border: 1px solid var(--bg-card-border);
            border-radius: 24px;
            box-shadow: 0 20px 50px rgba(0, 0, 0, 0.6), 0 0 30px var(--accent-red-glow);
            overflow: hidden;
            animation: fadeIn 0.5s cubic-bezier(0.16, 1, 0.3, 1);
        }}

        @keyframes fadeIn {{
            from {{ opacity: 0; transform: translateY(20px) scale(0.98); }}
            to {{ opacity: 1; transform: translateY(0) scale(1); }}
        }}

        .header {{
            padding: 2.5rem 2.5rem 1.5rem;
            border-bottom: 1px solid rgba(255, 255, 255, 0.08);
            display: flex;
            align-items: center;
            gap: 1.5rem;
        }}

        .icon-box {{
            width: 64px;
            height: 64px;
            border-radius: 18px;
            background: rgba(255, 71, 87, 0.12);
            border: 1px solid rgba(255, 71, 87, 0.3);
            display: flex;
            align-items: center;
            justify-content: center;
            color: var(--accent-red);
            font-size: 2rem;
            flex-shrink: 0;
            box-shadow: 0 0 20px var(--accent-red-glow);
        }}

        .header-text {{
            flex-grow: 1;
        }}

        .badge {{
            display: inline-block;
            padding: 4px 12px;
            border-radius: 20px;
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 1px;
            text-transform: uppercase;
            background: rgba(255, 71, 87, 0.15);
            color: var(--accent-red);
            border: 1px solid rgba(255, 71, 87, 0.3);
            margin-bottom: 0.5rem;
        }}

        .header-text h1 {{
            font-size: 1.75rem;
            font-weight: 700;
            color: var(--text-primary);
            line-height: 1.2;
        }}

        .header-text p {{
            color: var(--text-secondary);
            font-size: 0.95rem;
            margin-top: 4px;
        }}

        .content {{
            padding: 2rem 2.5rem;
        }}

        .metrics-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 1.25rem;
            margin-bottom: 2rem;
        }}

        .metric-card {{
            background: rgba(255, 255, 255, 0.03);
            border: 1px solid rgba(255, 255, 255, 0.06);
            border-radius: 14px;
            padding: 1rem 1.25rem;
            transition: all 0.2s ease;
        }}

        .metric-card:hover {{
            background: rgba(255, 255, 255, 0.05);
            border-color: rgba(255, 255, 255, 0.12);
            transform: translateY(-2px);
        }}

        .metric-label {{
            font-size: 0.8rem;
            color: var(--text-muted);
            text-transform: uppercase;
            letter-spacing: 0.5px;
            font-weight: 500;
        }}

        .metric-value {{
            font-size: 1.1rem;
            font-weight: 600;
            color: var(--text-primary);
            margin-top: 4px;
            word-break: break-word;
        }}

        .error-message-box {{
            background: rgba(255, 71, 87, 0.06);
            border-left: 4px solid var(--accent-red);
            border-radius: 8px;
            padding: 1.25rem;
            margin-bottom: 2rem;
        }}

        .error-message-box h3 {{
            font-size: 0.9rem;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            color: var(--accent-red);
            margin-bottom: 6px;
        }}

        .error-message-box p {{
            font-size: 1rem;
            color: #f1f5f9;
            line-height: 1.5;
            font-family: 'Fira Code', monospace;
        }}

        .traceback-section {{
            margin-bottom: 2rem;
        }}

        .section-title {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.75rem;
        }}

        .section-title h2 {{
            font-size: 1.1rem;
            font-weight: 600;
            color: var(--text-primary);
        }}

        .btn-copy {{
            background: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(255, 255, 255, 0.15);
            color: var(--text-secondary);
            padding: 6px 14px;
            border-radius: 8px;
            font-size: 0.85rem;
            font-family: 'Outfit', sans-serif;
            cursor: pointer;
            transition: all 0.2s ease;
        }}

        .btn-copy:hover {{
            background: rgba(255, 255, 255, 0.15);
            color: var(--text-primary);
        }}

        .traceback-box {{
            background: var(--code-bg);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 12px;
            padding: 1.25rem;
            overflow-x: auto;
            max-height: 340px;
            overflow-y: auto;
        }}

        .traceback-box pre {{
            font-family: 'Fira Code', monospace;
            font-size: 0.85rem;
            color: var(--code-text);
            line-height: 1.6;
            white-space: pre-wrap;
            word-break: break-all;
        }}

        .actions {{
            display: flex;
            gap: 1rem;
            flex-wrap: wrap;
            justify-content: flex-end;
            padding-top: 1rem;
            border-top: 1px solid rgba(255, 255, 255, 0.08);
        }}

        .btn {{
            padding: 10px 22px;
            border-radius: 10px;
            font-size: 0.95rem;
            font-weight: 600;
            font-family: 'Outfit', sans-serif;
            cursor: pointer;
            text-decoration: none;
            transition: all 0.2s cubic-bezier(0.16, 1, 0.3, 1);
            display: inline-flex;
            align-items: center;
            gap: 8px;
        }}

        .btn-primary {{
            background: var(--accent-red);
            color: #ffffff;
            border: none;
            box-shadow: 0 4px 15px var(--accent-red-glow);
        }}

        .btn-primary:hover {{
            background: #ff6b81;
            transform: translateY(-2px);
            box-shadow: 0 6px 20px var(--accent-red-glow);
        }}

        .btn-secondary {{
            background: rgba(255, 255, 255, 0.06);
            color: var(--text-primary);
            border: 1px solid rgba(255, 255, 255, 0.12);
        }}

        .btn-secondary:hover {{
            background: rgba(255, 255, 255, 0.12);
            transform: translateY(-2px);
        }}

        .toast {{
            position: fixed;
            bottom: 24px;
            right: 24px;
            background: #10b981;
            color: #ffffff;
            padding: 12px 20px;
            border-radius: 10px;
            font-size: 0.9rem;
            font-weight: 500;
            box-shadow: 0 10px 25px rgba(0,0,0,0.5);
            opacity: 0;
            transform: translateY(20px);
            transition: all 0.3s ease;
            pointer-events: none;
        }}

        .toast.show {{
            opacity: 1;
            transform: translateY(0);
        }}
    </style>
</head>
<body>

<div class="container">
    <div class="header">
        <div class="icon-box">
            &#9888;
        </div>
        <div class="header-text">
            <span class="badge">Pipeline Failure</span>
            <h1>{error_title}</h1>
            <p>An issue interrupted the AWQM NOWCAST execution workflow.</p>
        </div>
    </div>

    <div class="content">
        <div class="metrics-grid">
            <div class="metric-card">
                <div class="metric-label">Pipeline Stage</div>
                <div class="metric-value">{pipeline_step}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Target Station</div>
                <div class="metric-value">{station_info}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Target Parameter</div>
                <div class="metric-value">{variable_info}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Timestamp</div>
                <div class="metric-value">{timestamp}</div>
            </div>
        </div>

        <div class="error-message-box">
            <h3>Exception Detail</h3>
            <p>{error_message}</p>
        </div>

        <div class="traceback-section">
            <div class="section-title">
                <h2>Diagnostic Traceback</h2>
                <button class="btn-copy" onclick="copyTraceback()">Copy Traceback</button>
            </div>
            <div class="traceback-box">
                <pre id="traceback-text">{trace_content}</pre>
            </div>
        </div>

        <div class="actions">
            <button class="btn btn-secondary" onclick="downloadDiagnostics()">Download JSON Log</button>
            <button class="btn btn-primary" onclick="location.reload()">Reload Error Page</button>
        </div>
    </div>
</div>

<div id="toast" class="toast">Traceback copied to clipboard!</div>

<script>
    function copyTraceback() {{
        const text = document.getElementById('traceback-text').innerText;
        navigator.clipboard.writeText(text).then(() => {{
            const toast = document.getElementById('toast');
            toast.classList.add('show');
            setTimeout(() => toast.classList.remove('show'), 2500);
        }});
    }}

    function downloadDiagnostics() {{
        const data = {{
            error_title: "{error_title}",
            error_message: "{error_message}",
            pipeline_step: "{pipeline_step}",
            station: "{station_info}",
            variable: "{variable_info}",
            timestamp: "{timestamp}",
            stack_trace: document.getElementById('traceback-text').innerText
        }};
        const blob = new Blob([JSON.stringify(data, null, 2)], {{ type: 'application/json' }});
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `error_diagnostic_${{Date.now()}}.json`;
        a.click();
        URL.revokeObjectURL(url);
    }}
</script>

</body>
</html>
"""

    abs_output = os.path.abspath(output_path)
    os.makedirs(os.path.dirname(abs_output), exist_ok=True)
    with open(abs_output, "w", encoding="utf-8") as f:
        f.write(html_content)

    return abs_output


def serve_error_page(html_path: str = "error_page.html", port: int = 8080, open_browser: bool = False):
    """
    Launch a lightweight background HTTP server to display the error HTML page.

    Spawns a daemon thread with Python's built-in `socketserver.TCPServer` and `http.server.SimpleHTTPRequestHandler`
    to host the generated HTML error report on the specified port.

    Args:
        html_path (str, optional): File path to the generated HTML error page. Defaults to "error_page.html".
        port (int, optional): Port to bind HTTP server. Defaults to 8080.
        open_browser (bool, optional): Whether to launch system web browser automatically. Defaults to False.

    Returns:
        None: Server runs asynchronously in a daemon thread.
    """
    if not os.path.exists(html_path):
        print(f"[ErrorHandler] Specified HTML page '{html_path}' does not exist.")
        return

    abs_dir = os.path.dirname(os.path.abspath(html_path))
    filename = os.path.basename(html_path)

    class CustomHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=abs_dir, **kwargs)

        def do_GET(self):
            if self.path == "/" or self.path == f"/{filename}":
                self.path = f"/{filename}"
            return super().do_GET()

        def log_message(self, format, *args):
            pass  # Silence HTTP server logs to stdout

    try:
        server = socketserver.TCPServer(("", port), CustomHandler)
        server_thread = threading.Thread(target=server.serve_forever, daemon=True)
        server_thread.start()

        url = f"http://localhost:{port}/{filename}"
        print(f"\n=======================================================")
        print(f"[ERROR PAGE DISPLAYED] An error occurred in the pipeline.")
        print(f"Error HTML Page generated at: file://{os.path.abspath(html_path)}")
        print(f"Server active at: {url}")
        print(f"=======================================================\n")

        if open_browser:
            webbrowser.open(url)

    except Exception as e:
        print(f"[ErrorHandler] Could not start HTTP server on port {port}: {e}")
        print(f"Error page saved locally to: file://{os.path.abspath(html_path)}")


def handle_pipeline_error(
    exception: Exception,
    pipeline_step: str = "Pipeline Execution",
    station: str = "N/A",
    variable: str = "N/A",
    serve_http: bool = True,
    port: int = 8080
):
    """
    Catch, log, and render pipeline errors into an error HTML page.

    High-level entry point called during exception handling. Extracts traceback information, delegates to
    `generate_html_error_page`, and optionally starts an embedded HTTP server via `serve_error_page`.

    Args:
        exception (Exception): Caught Python exception object.
        pipeline_step (str, optional): Name of pipeline stage. Defaults to "Pipeline Execution".
        station (str, optional): Target station identifier. Defaults to "N/A".
        variable (str, optional): Target variable identifier. Defaults to "N/A".
        serve_http (bool, optional): Whether to launch local HTTP server for error page. Defaults to True.
        port (int, optional): Server port. Defaults to 8080.

    Returns:
        str: Path to the generated HTML error page file.
    """
    error_title = type(exception).__name__
    error_message = str(exception)
    stack_trace = traceback.format_exc()

    html_file = generate_html_error_page(
        error_title=error_title,
        error_message=error_message,
        pipeline_step=pipeline_step,
        station_info=station,
        variable_info=variable,
        stack_trace=stack_trace,
        output_path="error_page.html"
    )

    if serve_http:
        serve_error_page(html_path=html_file, port=port)

    return html_file

