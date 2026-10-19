# RIVET — Final hand-off: M0 complete

CP4 diterima berdasarkan instruksi bersyarat owner: batas shoulder_joint dikoreksi menjadi -90° sampai +105°; kedua endpoint diuji dengan semua joint lain nol dan tidak menunjukkan interference volume antar-link. Geometri tidak berubah. Semua joint dikembalikan ke nol, timeline sehat, dan seluruh desain tersimpan lengkap di cloud.

Robot: **RIVET_robot v11**, deskripsi versi tepat **M0 complete – shoulder limit +105°**.

## Desain, versi, dan massa akhir
| Desain | Versi | Massa kg |
|---|---:|---:|
| RIVET_robot — massa bergerak |11|2.915180819|
| base_link — fixed, tidak termasuk massa bergerak |11|1.856390400|
| RIVET_tool_suction |2|0.065591298|
| RIVET_tool_magnet |1|0.110463333|
| RIVET_tool_camera |1|0.098393559|

Suction v2 dipertahankan tanpa perubahan sesuai instruksi owner. Deskripsi versi lamanya masih menyebut exception massa; exception tersebut telah ditutup oleh aturan massa tool yang disetujui. Semua tool <=0.20 kg; massa mengikuti geometri dan material aktual.

## Verifikasi akhir
| Pemeriksaan | Hasil |
|---|---|
| shoulder_joint +105°, joint lain nol | Tidak ada interference volume antar-link |
| shoulder_joint -90°, joint lain nol | Tidak ada interference volume antar-link |
| Limit bahu di Fusion | Minimum -90°, maksimum +105°, keduanya aktif |
| Origin / axis bahu | (60,0,145) mm / -X, tetap |
| Geometri | Volume dan massa setiap body tidak berubah |
| Reset | Semua joint bergerak nol; TCP (60,0,805) mm |
| Timeline | Sehat |
| Penyimpanan | Robot v11; ketiga tool pada versi di atas; cloud complete, dokumen tidak termodifikasi |

Pengujian ini menggantikan temuan bahu +110° pada CP4. +110° sekarang berada di luar batas gerak. Pengujian endpoint tidak menyatakan seluruh kombinasi joint bebas benturan.

## Frame untuk tools.yaml
Units Fusion mm; gunakan metre untuk konfigurasi ROS.

| Tool | Origin lokal | TCP / camera frame lokal, mm | TCP / camera frame lokal, m |
|---|---|---|---|
| suction | (0,0,0) | (0,0,85) | (0,0,0.085) |
| magnet | (0,0,0) | (0,0,65) | (0,0,0.065) |
| camera | (0,0,0) | (0,0,63) | (0,0,0.063) |

Origin tool adalah pusat top face grip block; +Z menjauhi gripper. Optical axis camera adalah +Z. Dalam robot zero pose ketika dijepit, tool origin berada di (60,0,795) mm, grip block bottom di Z820, ridge centre di Z805. Offset origin tool dari flange face adalah (0,0,60) mm; dari TCP gripper adalah (0,0,-10) mm. Pin atas kosmetik dan tidak perlu menyentuh body gripper.

## Semua koreksi spesifikasi yang diterima
1. **Carriage stack-up:** block 120×60×25 mm pada Z25–50, channel terbuka ke bawah lebar40 mm/depth15 mm; plate120×100×15 pada Z50–65. J0 tetap (60,0,52.5), +X, travel0–1280 mm.
2. **Elbow limit:** dari ±150° menjadi ±120° di Fusion, tanpa perubahan origin atau geometri pada perubahan limit.
3. **Pad distal:** Rubber tebal2 mm, Z795–820, full Y20 mm. V-groove90°, centreZ805, depth2 mm dari permukaan pad. Pad sebagai contactface: tertutupX60, gap80 mm pada stroke40 per finger, gap30 mm pada stroke15.
4. **Gripper body/guide:** body120×40×35 mm, X0–120,Z735–770, guide120 mm; finger/joint/TCP tetap. Footprint finger full-stroke berada dalam body.
5. **Grip block placement/pins:** topZ795,bottomZ820 saat dijepit dalam robotzero; pins kosmetik, tidak harus kontak body.
6. **Reaching pose:** TCP di bawahZ0 diterima; bench tidak dimodelkan.
7. **Tool mass rule:** target estimasi dan toleransi±25% diganti dengan massa aktual dan acceptance masing-masing<=0.20 kg; dilarang mengubah material/geometri untuk mengejar target. Suctionv2 diterima persis sebagaimana dibuat.
8. **Shoulder limit final:** minimum tetap-90°, maksimum+110° diganti+105°, geometri tetap. Kedua endpoint lulus; sesuai instruksi owner hasil ini otomatis menerima CP4 tanpa laporan ulang checkpoint.

Penyesuaian robot melalui Spec7.3 yang telah diterima pada checkpoint sebelumnya: semua dummy tetapSteel, ukuran final diameter×panjang(mm): J0 40×20; J1 30×20; J2 30×15; J3 20×15; J4 30×25; J5 25×15; J6 20×20; gripper25×40. Crossbar siku diturunkan5 mm dalamS3 untuk clearance, tanpa perubahan origin/link length.

## Inventaris robot akhir
| Link | Material | Massa kg |
|---|---|---:|
| base_link | Aluminum 6061 | 1.856390400 |
| flange | Aluminum 6061 | 0.038569620 |
| wrist_2 | Aluminum 6061 + Steel | 0.137663387 |
| wrist_1 | Aluminum 6061 + Steel | 0.199436631 |
| upper_arm | Aluminum 6061 + Steel | 0.648051013 |
| carriage | Aluminum 6061 + Steel | 0.611072419 |
| turret | Aluminum 6061 + Steel | 0.592310551 |
| forearm | Aluminum 6061 + Steel | 0.456458568 |
| gripper_base | ABS Plastic + Steel | 0.212302950 |
| finger_right | ABS Plastic + Rubber | 0.009657840 |
| finger_left | ABS Plastic + Rubber | 0.009657840 |

## Joint akhir
Koordinat origin mm pada zero pose. Batas revolute dalam derajat.

| Joint | Tipe | Parent → child | Origin | Axis | Batas |
|---|---|---|---|---|---|
| rail_joint | Slider | base_link → carriage | (60,0,52.5) | +X |0–1280 mm|
| base_yaw_joint | Revolute | carriage → turret | (60,0,65) | +Z |-170°..170°|
| shoulder_joint | Revolute | turret → upper_arm | (60,0,145) | -X |-90°..105°|
| elbow_joint | Revolute | upper_arm → forearm | (60,0,425) | -X |-120°..120°|
| wrist_roll_1_joint | Revolute | forearm → wrist_1 | (60,0,615) | +Z |-180°..180°|
| wrist_pitch_joint | Revolute | wrist_1 → wrist_2 | (60,0,675) | -X |-120°..120°|
| wrist_roll_2_joint | Revolute | wrist_2 → flange | (60,0,675) | +Z |-180°..180°|
| gripper_mount | Rigid | flange → gripper_base | (60,0,735) | — |—|
| finger_left_joint | Slider | gripper_base → finger_left | (60,0,770) | -X |0–40 mm|
| finger_right_joint | Slider | gripper_base → finger_right | (60,0,770) | +X |0–40 mm|

11 links, 10 joints, base_link grounded. Tidak ada root body lepas, as-built joint, atau rigid group. Struktur dan semua batas sesuai spesifikasi terkoreksi.

## Asumsi geometri yang dipertahankan
- Sumbu spec sama dengan Fusion; mm dan parametric. Project/folder RIVET yang sudah ada dipakai.
- Wall robot3 mm; rail berupa tube terbuka ujung, carriage/endstops shell tertutup. J0 dummy berpusat(60,-70,57.5), sumbuX, tanpa detail mounting tambahan.
- Turret platesY±35,Z105–180,boreØ20. J1motor mulaiZ70; shoulder motor mulaiX108.
- Beam fillet5 mm; forearm taper0.5°; interfaceØ50,Z569–615. Elbowcrossbar82×50×10,Z375–385; platesX19–29/91–101,Y±25,Z375–460.
- Wrist yokeY±20,Z630–700. Flange hollow dengan boss internal untuk lubang pin6 mm; boss tetap dalam envelope luar.
- Guide gripper120×6×1 padaZ769–770. ABS fingers kiriX46–58,kananX62–74; pad2 mm mengisi menujuX60. Motor gripperX45–85,Y0,Z752.5,axisX.
- Tools solid. Grip block identik30×20×25, ridges90°/2 mm,Z10; pinsØ4×4 padaX±8,Z-4..0. Docklip36×26×3 padaZ25–28, di sisi setelah blockbottom dan di luar zona pad.
- Aluminium suction/magnet digabung agar overlap tidak menggandakan massa. Housing camera memiliki recess36×26×3 ditempati docklipaluminium, envelope tetap40×40×30; lensABS berpenampilan hitam. Cup berupa solidfrustumRubberØ12→24×10.

## Isi paket dan status selesai
Paket ini memuat hand-off, progress log, bukti pengujian akhir, dan screenshot geometri terkini. Gambar CP4 tetap berlaku karena perbaikan akhir hanya mengubah limit bahu. Desain CAD tersimpan dalam Fusion cloud pada versi yang tercantum; ZIP ini bukan ekspor CAD/URDF.

M0 dalam Fusion **selesai dan diterima**. Ekspor URDF serta uji Gazebo berada di luar scope pekerjaan ini dan belum dilakukan. Tidak ada persetujuan checkpoint yang masih tertunda.