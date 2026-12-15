"""MOCK 오답노트 + 개인 성적표 자동 생성 (GitHub Actions에서 실행)

구글 시트의 "MOCK 자동화 > 실행" 버튼이 이 스크립트를 실행시킵니다.
  1) Apps Script 웹앱에서 작업 내용(학생, 틀린 문제, 정답률, 정답/단원/난이도)과 문제 이미지 ZIP을 받아옴
  2) Streamlit 앱(app.py)에 이미 있는 함수로 오답노트 PDF와 성적표 PDF/PNG를 만듦
  3) 만든 파일을 Apps Script 웹앱으로 보내면, 웹앱이 Drive에 저장하고 메일 초안을 만듦

환경 변수 (GitHub > Settings > Secrets and variables > Actions):
  WEBAPP_URL    Apps Script 웹앱 주소 (.../exec)
  WEBAPP_TOKEN  Apps Script가 만들어 준 연결 암호
  JOB_ID        작업 번호 (버튼이 자동으로 넘겨줌)
"""
import base64
import glob
import importlib
import io
import logging
import os
import re
import sys
import traceback
import warnings

import requests

URL = os.environ.get("WEBAPP_URL", "").strip()
TOKEN = os.environ.get("WEBAPP_TOKEN", "").strip()
JOB_ID = os.environ.get("JOB_ID", "").strip()
OUT_DIR = "auto_output"
NUM_Q = 22


def call(method, **payload):
    """웹앱 호출. Apps Script는 응답을 다른 주소로 넘겨주므로(302) 그대로 따라간다."""
    payload["token"] = TOKEN
    if method == "GET":
        r = requests.get(URL, params=payload, timeout=300)
    else:
        r = requests.post(URL, json=payload, timeout=300)
    try:
        data = r.json()
    except Exception:
        raise RuntimeError(
            "웹앱이 JSON이 아닌 응답을 보냈습니다. Apps Script 배포의 '액세스 권한'이 "
            "'모든 사용자'인지, WEBAPP_URL이 /exec 로 끝나는 최신 배포 주소인지 확인하세요.\n"
            f"(HTTP {r.status_code}) {r.text[:200]}"
        )
    if not data.get("ok"):
        raise RuntimeError(f"웹앱 오류: {data.get('error')}")
    return data


def load_app_module():
    """오답노트/성적표 함수가 들어 있는 Streamlit 파일을 찾아 화면 없이 불러온다."""
    logging.disable(logging.CRITICAL)  # Streamlit의 '화면 없이 실행' 경고 숨김
    warnings.filterwarnings("ignore")
    name = os.environ.get("APP_MODULE", "").strip()
    if not name:
        for path in sorted(glob.glob("*.py")):
            if path == os.path.basename(__file__):
                continue
            with open(path, encoding="utf-8") as f:
                if "create_report_pdf_reportlab_tab4" in f.read():
                    name = path[:-3]
                    break
    if not name:
        raise RuntimeError("create_report_pdf_reportlab_tab4 함수가 들어 있는 .py 파일을 찾지 못했습니다.")
    sys.path.insert(0, os.getcwd())
    mod = importlib.import_module(name)
    logging.disable(logging.NOTSET)
    need = ["extract_zip_to_dict", "create_student_pdf", "create_report_pdf_reportlab_tab4",
            "render_pdf_first_page_to_png_bytes4"]
    missing = [n for n in need if not hasattr(mod, n)]
    if missing:
        raise RuntimeError(f"{name}.py 에 필요한 함수가 없습니다: {missing}")
    if not getattr(mod, "font_ready", False):
        raise RuntimeError("fonts 폴더에 NanumGothic.ttf / NanumGothicBold.ttf 가 없습니다.")
    return mod


def int_keys(d):
    out = {}
    for k, v in (d or {}).items():
        try:
            out[int(k)] = v
        except Exception:
            pass
    return out


def safe_name(s):
    return re.sub(r'[\\/:*?"<>|]', "-", str(s)).strip()


def send_file(name, kind, path):
    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode()
    call("POST", action="file", job=JOB_ID, name=name, kind=kind,
         filename=os.path.basename(path), data=data)


def main():
    if not (URL and TOKEN and JOB_ID):
        raise SystemExit("WEBAPP_URL / WEBAPP_TOKEN / JOB_ID 가 설정되지 않았습니다.")

    job = call("GET", action="job", job=JOB_ID)["job"]
    title = safe_name(job["title"])
    students = job["students"]
    print(f"작업: {title} / 학생 {len(students)}명")

    app = load_app_module()

    zip_b64 = call("GET", action="zip", job=JOB_ID)["data"]
    m1_imgs, m2_imgs = app.extract_zip_to_dict(io.BytesIO(base64.b64decode(zip_b64)))
    print(f"문제 이미지: M1 {len(m1_imgs)}개 / M2 {len(m2_imgs)}개")

    mock = job["mock"]
    meta = {m: int_keys(mock.get(m)) for m in ("m1", "m2")}
    ans = {m: {q: v.get("ans", "") for q, v in meta[m].items()} for m in meta}
    topic = {m: {q: v.get("topic", "") for q, v in meta[m].items()} for m in meta}
    diff = {m: {q: str(v.get("diff", "")).upper() for q, v in meta[m].items()} for m in meta}
    acc = {m: int_keys(job["accuracy"].get(m)) for m in ("m1", "m2")}

    os.makedirs(OUT_DIR, exist_ok=True)
    results = []
    for stu in students:
        name = stu["name"]
        res = {"name": name, "pdf": False, "png": False, "missing": [], "error": ""}
        try:
            wrong = {m: [int(q) for q in stu[m].get("wrong", [])] for m in ("m1", "m2")}
            answers = {m: {str(k): v for k, v in (stu[m].get("answers") or {}).items()} for m in ("m1", "m2")}

            # --- 성적표 (PDF -> PNG) ---
            report_pdf = os.path.join(OUT_DIR, f"{safe_name(name)}_{job['date']}.pdf")
            app.create_report_pdf_reportlab_tab4(
                output_path=report_pdf,
                title=job.get("report_title") or "SAT Math Report",
                subtitle=job["title"],
                gen_date_str=job["date_dash"],
                student_name=name,
                m1_meta={"score": stu["m1"]["score"], "dt": stu["m1"].get("dt") or "-", "time": stu["m1"].get("time") or "-"},
                m2_meta={"score": stu["m2"]["score"], "dt": stu["m2"].get("dt") or "-", "time": stu["m2"].get("time") or "-"},
                ans_m1=ans["m1"], ans_m2=ans["m2"],
                wr_m1=acc["m1"], wr_m2=acc["m2"],
                wrong_m1=set(wrong["m1"]), wrong_m2=set(wrong["m2"]),
                topic_m1=topic["m1"], topic_m2=topic["m2"],
                diff_m1=diff["m1"], diff_m2=diff["m2"],
                footer_left_text=getattr(app, "FOOTER_LEFT_TEXT", ""),
            )
            png_path = report_pdf[:-4] + ".png"
            with open(png_path, "wb") as f:
                f.write(app.render_pdf_first_page_to_png_bytes4(report_pdf, zoom=2.0))
            send_file(name, "png", png_path)
            res["png"] = True

            # --- 오답노트 (틀린 문제가 하나라도 있을 때만) ---
            if wrong["m1"] or wrong["m2"]:
                items = {}
                for m, imgs in (("m1", m1_imgs), ("m2", m2_imgs)):
                    items[m] = []
                    for q in wrong[m]:
                        if str(q) in imgs:
                            items[m].append((str(q), imgs[str(q)]))
                        else:
                            res["missing"].append(f"{m.upper()}-{q}")
                pdf_path = app.create_student_pdf(
                    safe_name(name), items["m1"], items["m2"], title, OUT_DIR,
                    m1_ans=answers["m1"], m2_ans=answers["m2"],
                )
                if pdf_path:
                    send_file(name, "pdf", pdf_path)
                    res["pdf"] = True
            print(f"  완료: {name}" + (f" (이미지 없음: {res['missing']})" if res["missing"] else ""))
        except Exception as e:
            res["error"] = f"{type(e).__name__}: {e}"
            print(f"  오류: {name} - {res['error']}")
            traceback.print_exc()
        results.append(res)

    done = call("POST", action="done", job=JOB_ID, results=results)
    print("마무리:", done.get("summary"))
    if any(r["error"] for r in results):
        raise SystemExit("일부 학생에서 오류가 났습니다. 위 기록을 확인하세요.")


if __name__ == "__main__":
    try:
        main()
    except BaseException as e:
        if isinstance(e, SystemExit) and not e.code:
            raise
        # 실패 사실을 시트 쪽에도 남긴다 (실패해도 조용히 넘어가지 않게)
        try:
            call("POST", action="fail", job=JOB_ID, error=f"{type(e).__name__}: {e}"[:500])
        except Exception:
            pass
        raise
