# ชุดข้อมูลข้าวไทยและโฮสต์สำหรับเว็บคัดกรอง

ชุด **Juthatip Nakok v12** ตรงกับพันธุ์ กข6 และขาวดอกมะลิ 105 มากที่สุดในแหล่งที่พบ โดยมีกรอบตำแหน่งเมล็ด 1,000 ภาพ เหมาะสำหรับตรวจสอบเพื่อเสริมการฝึกตัวตรวจจับ ส่วนป้ายข้าวดีและข้าวเสียใช้ภาพใน Google Drive ของโครงงานเป็นแหล่งตั้งต้น สำหรับเว็บ Flask มี Render Free และ Vercel Hobby เป็นตัวเลือกสำหรับเดโม ทั้งคู่ควรทดลองกับโมเดลจริงและวัดความเร็วหลังระบบพักก่อนเลือกใช้ [Juthatip Nakok v12](https://universe.roboflow.com/juthatip-nakok/rice-seed-classification-92sbu/dataset/12) [Render Free](https://render.com/docs/free) [Vercel Hobby](https://vercel.com/docs/plans/hobby)

## 1,000 ภาพพร้อมป้าย กข6 และขาวดอกมะลิ 105

**Juthatip Nakok v12** ระบุคลาส `RD6` และ `KDML105` ภายใต้ CC BY 4.0 มีภาพฝึก 700 ภาพ ภาพตรวจสอบ 200 ภาพ และภาพทดสอบ 100 ภาพ เวอร์ชันนี้ระบุว่าไม่มีการประมวลผลล่วงหน้าหรือเพิ่มภาพด้วยการดัดแปลง ควรตรวจภาพตัวอย่างว่าเป็นข้าวเปลือกก่อนนำมาใช้ และลงชื่อเข้า Roboflow เพื่อส่งออก ZIP ชุด **Kunwadee Leelagud** มีชื่อโครงการ จำนวนภาพ และรายชื่อคลาสตรงกัน จึงควรตรวจหาภาพซ้ำระหว่างสองชุดและกับภาพเดิมด้วยแฮชและการเทียบภาพใกล้เคียงก่อนแบ่งชุดทดสอบ [Juthatip Nakok v12](https://universe.roboflow.com/juthatip-nakok/rice-seed-classification-92sbu/dataset/12) [Kunwadee Leelagud](https://universe.roboflow.com/kunwadee-leelagud-ppblb/rice-seed-classification-7vuog) [คู่มือส่งออก Roboflow](https://roboflow.com/blog/deploy-custom-model-weights-roboflow)

**KMITL** เผยแพร่ชุด segmentation ข้าวเปลือก **1,404 และ 1,725 ภาพ** ภายใต้ CC BY 4.0 ทั้งสองชุดใช้ป้าย `pathum` และ `thaihommali` เหมาะเป็นตัวเลือกเสริมสำหรับหาเมล็ดโดยรวม และต้องยืนยันพันธุ์ก่อนใช้ป้าย `thaihommali` เป็นขาวดอกมะลิ 105 งานของ **สวทช.** ใช้ภาพสแกนข้าวเปลือกไทย 14 พันธุ์ รวมทั้งสองพันธุ์เป้าหมาย โดยระบุกรมการข้าวเป็นแหล่งข้อมูล ชุดนี้เป็นทางเลือกสำหรับติดต่อขอข้อมูล เมื่อได้รับสิทธิ์แล้วควรประเมินแยกจากภาพโทรศัพท์เพราะสภาพการถ่ายต่างกัน [KMITL Paddy-Dataset](https://universe.roboflow.com/king-mongkuts-institute-of-technology-ladkrabang-jlx4d/paddy-dataset) [KMITL Paddy_Dataset](https://universe.roboflow.com/king-mongkuts-institute-of-technology-ladkrabang-jlx4d/paddy_dataset) [งานวิจัย สวทช.](https://www.nstda.or.th/openarchive/wp-content/uploads/tainacan-items/2494/115778/Development-of-Paddy-Rice-Seed-Classification-Process-using-Machine-Learning-Techniques-for-Automatic-Grading-Machine.pdf)

ชุดภายนอกข้างต้นเป็นแหล่งที่พบสำหรับตรวจสอบก่อนนำเข้า สถานะปัจจุบันยังรอไฟล์ส่งออก การตรวจชนิดภาพ และการตรวจความซ้ำ สำหรับงานประเมินคุณภาพยังไม่มีชุดเปิดที่ยืนยันทั้งพันธุ์ไทยและป้ายข้าวดีหรือข้าวเสีย ชุดภายนอกจึงใช้เสริมงานตรวจจับตำแหน่งหรือจำแนกพันธุ์ตามป้ายที่ยืนยันได้

## โฮสต์ฟรีรองรับ Flask และมีข้อจำกัดต่างกัน

**Render Free** รองรับ Flask ผ่าน Gunicorn มี RAM **512 MB**, CPU **0.1 คอร์** และ **750 ชั่วโมงต่อเดือน** ต่อ workspace ระบบพักเมื่อไม่มีคำขอ 15 นาทีและอาจใช้เวลาปลุกประมาณหนึ่งนาที ไฟล์ที่แอปเขียนระหว่างทำงานอยู่บนดิสก์ชั่วคราว จึงเหมาะกับเดโมที่โหลดโมเดลจากไฟล์ที่มากับแอปและคืนผลเป็น JSON ควรวัดขนาด RAM สูงสุดและความหน่วงจริงก่อนเผยแพร่ [คู่มือ Render Flask](https://render.com/docs/deploy-flask) [ทรัพยากร Render](https://render.com/articles/from-side-project-to-production-scaling-your-first-app) [Render Free](https://render.com/docs/free)

**Vercel Hobby** รองรับ Flask สำหรับเดโมส่วนตัวที่ไม่ใช่เชิงพาณิชย์ มี RAM **2 GB** จำกัดขนาด Python bundle แบบไม่บีบอัด **500 MB** และจำกัดคำขอกับคำตอบฝั่งละ **4.5 MB** โดยแผนระบุ Active CPU **4 ชั่วโมงต่อเดือน** การย่อภาพในเบราว์เซอร์แล้วส่งกลับเฉพาะพิกัดกรอบช่วยคุมขนาดทั้งสองทาง เงื่อนไขบริการกำหนดอายุขั้นต่ำ **16 ปี** สำหรับบัญชี [คู่มือ Vercel Flask](https://vercel.com/docs/frameworks/backend/flask) [ข้อจำกัด Functions](https://vercel.com/docs/functions/limitations) [Vercel Hobby](https://vercel.com/docs/plans/hobby) [เงื่อนไข Vercel](https://vercel.com/legal/terms)

## เปรียบเทียบ YOLO ก่อนเลือกโมเดลเผยแพร่

การทดลองเพิ่ม YOLO ควรใช้ภาพหลายเมล็ดที่มีกรอบอ้างอิงและเทียบกับตัวตรวจจับตั้งต้นบนภาพชุดเดียวกัน ติดตามความแม่นยำการตรวจจับ ความคลาดเคลื่อนของจำนวนเมล็ด และเวลาประมวลผลต่อภาพ หากเลือก **Ultralytics YOLO** ให้ตรวจเงื่อนไข AGPL-3.0 หรือ Enterprise สำหรับการเผยแพร่แอปและน้ำหนักที่ฝึก การส่งออกเป็น ONNX ยังคงต้องพิจารณาสิทธิ์ของโมเดลต้นทางด้วย [Ultralytics Licensing](https://www.ultralytics.com/license)

## ชุดที่ตรวจเพิ่ม

- **Rang test_rang** มี 64 ภาพแบบกรอบตรวจจับ ภายใต้ CC BY 4.0 ผู้เผยแพร่ใช้ป้าย เช่น `KD15`, `KD79` และ `PSL80` แต่ไม่มีคำอธิบายการถ่ายหรือคีย์เทียบชื่อพันธุ์ และมีป้ายที่อาจหมายถึงพันธุ์เดียวกัน เช่น `KDML105` กับ `ML105` ดาวน์โหลดได้ 4 ภาพตัวอย่างสาธารณะที่ให้ไว้บนหน้าโครงการ ขนาดด้านยาว 200 พิกเซล เก็บที่ `data/external/rang-preview` ใช้ดูกรณีพื้นเข้มและเมล็ดซ้อน ภาพชุดเต็มและป้ายกรอบยังเข้าไม่ถึงจากช่องทางที่ตรวจ [โครงการ Rang test_rang](https://universe.roboflow.com/rang-jjxs0/test_rang)
- **การทดลองจากศูนย์วิจัยข้าวขอนแก่น** มี กข6 กข15 ขาวดอกมะลิ 105 และชัยนาท 1 พันธุ์ละ 1,000 เมล็ด ใช้ภาพหลายช่วงคลื่นและระบุว่าการเข้าถึงต้องขออนุมัติจากกรมการข้าว ข้อมูลนี้เป็นแหล่งสำหรับสอบถามเพื่อทำการทดสอบภายนอก [บทความและเงื่อนไขข้อมูล](https://www.mdpi.com/2624-7402/8/8/348#sec7-agriEngineering-08-00348)
