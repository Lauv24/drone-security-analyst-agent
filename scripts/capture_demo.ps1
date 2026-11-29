# Capture real CLI output used to render the demo videos (videos/raw/*.txt)
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = ".\.venv\Scripts\python.exe"
$env:PYTHONIOENCODING = "utf-8"; $env:PYTHONWARNINGS = "ignore"; $env:COLUMNS = "165"; $env:NO_COLOR = "1"
New-Item -ItemType Directory -Force videos\raw | Out-Null
function Cap($name, [scriptblock]$cmd) { & $cmd 2>$null | Out-File -Width 400 -Encoding utf8 "videos\raw\$name.txt"; Write-Host "captured $name" }

Cap "v1_simulate" { & $py -m drone_agent simulate }
Cap "v1_run" { & $py -m drone_agent run --show-frames --embedder hash --db data/demo_tmp.db }
Cap "v2_house" { & $py -m drone_agent video data/sample_video/house_car_day.mp4 --perceiver gemini --start 12:00 --every 2 --max-frames 8 --zones driveway --db data/demo_video.db --embedder none }
Cap "v2_night" { & $py -m drone_agent video data/sample_video/carpark_night.mp4 --perceiver gemini --start 23:59 --every 4 --max-frames 9 --zones main_gate --db data/demo_video2.db --embedder none }
Cap "v3_truck" { & $py -m drone_agent query --object truck --limit 12 }
Cap "v3_person" { & $py -m drone_agent query --object person --start 23:00 --end 03:00 --limit 12 }
Cap "v3_semantic" { & $py -m drone_agent query --semantic "someone hanging around the entrance at night" --limit 5 }
Cap "v3_alerts" { & $py -m drone_agent query --alerts --min-severity low }
Cap "v3_summary" { & $py -m drone_agent summary }
Cap "v4_pytest" { & $py -m pytest -v -p no:warnings --no-header }
Cap "v4_bench" { & $py scripts\benchmark.py --days 5 }
Cap "v5_rule" { & $py -m drone_agent rule "alert me if an unknown person is at the north perimeter at night" }
