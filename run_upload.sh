#!/bin/bash
cd /mnt/d/WORK/_OTHERS/_SIDE_PROJECTS/qlora
source .venv/bin/activate
python3 simple_upload.py 2>&1 | tee upload_log.txt
