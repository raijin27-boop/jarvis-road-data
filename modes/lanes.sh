pip install -q mapbox-vector-tile pillow scikit-learn transformers
pip install -q --index-url https://download.pytorch.org/whl/cpu torch torchvision
python3 -u tools/arrow_crops.py data/osaka-lane-truth.json /tmp/cr 12 > /tmp/out/crops.log 2>&1
cp /tmp/cr/crops.json /tmp/out/
python3 -u tools/lanes_eval.py /tmp/cr data/arrow-labels.json /tmp/out 2>&1 | grep -v Warning
