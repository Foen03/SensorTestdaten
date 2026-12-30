"""Reject incompatible data before launching a reconstruction."""
from importlib import import_module
from common import *
import hashlib

def main():
    e = import_module("1_extract")
    r = e.reader()
    summary = r.get_summary()
    if not summary or not summary.statistics:
        raise ValueError("MCAP-Index/Statistik fehlt")
    counts = {c.topic:summary.statistics.channel_message_counts.get(i,0) for i,c in summary.channels.items()}
    for key in [LIDAR,IMAGE,CAMINFO,INSPVA,INSPVAX,"/tf_static"]:
        if not counts.get(key):
            raise ValueError(f"Topic fehlt oder leer: {key}")
    *_,p = next(r.iter_decoded_messages(topics=[LIDAR]))
    fields = [(f.name,f.offset,f.datatype) for f in p.fields]
    if p.is_bigendian or p.point_step!=26 or p.row_step!=26*p.width or fields!=[
        ('x',0,7),('y',4,7),('z',8,7),('intensity',12,7),('ring',16,4),('timestamp',18,8)]:
        raise ValueError(f"PointCloud2-Layout anpassen: {fields}")
    *_,im = next(r.iter_decoded_messages(topics=[IMAGE]))
    if (im.width,im.height,im.encoding)!=(1928,1200,'bayer_rggb8') or e.camera_model(r)[2]!=(1928,1200):
        raise ValueError("Kameramodell, Auflösung und Bayer-Format prüfen")
    tf = {(x.header.frame_id,x.child_frame_id) for *_,msg in r.iter_decoded_messages(topics=['/tf_static']) for x in msg.transforms}
    if not {('imu_link','pylon_camera'),('pylon_camera','rslidar'),('base_link','imu_link')}<=tf:
        raise ValueError(f"Unerwartete TF-Kette: {tf}")
    with MCAP.open("rb") as f:
        sha = hashlib.file_digest(f,'sha256').hexdigest()
    report = dict(file=MCAP.name,sha256=sha,topics=counts,fields=fields,
                  camera=[im.width,im.height,im.encoding],tf=sorted(tf))
    (OUT/'reports').mkdir(parents=True,exist_ok=True)
    save_json(OUT/'reports'/'input.json',report)
    print(MCAP.name,sha,counts[LIDAR],counts[IMAGE])
if __name__=="__main__":
    main()
