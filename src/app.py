import streamlit as st
import torch
import torch.nn as nn
import torchvision.models as models
from PIL import Image
import numpy as np
import cv2
from torchvision import transforms
import base64
import json
import os
import random
import hashlib
from datetime import datetime
import pandas as pd
import uuid

st.set_page_config(page_title="皮革瑕疵识别系统", layout="wide")

# ================== 文件 ==================
USER_FILE = "users.json"
LOG_FILE = "login_logs.json"
HIST_FILE = "history.json"
CODE_FILE = "sms_codes.json"
RECHARGE_FILE = "recharge_logs.json"
EARN_FILE = "earnings.json"
CHAT_FILE = "chat_logs.json"
DEV_SESSION_FILE = "dev_sessions.json"
AVATAR_DIR = "avatars"
os.makedirs(AVATAR_DIR, exist_ok=True)
DEV_PWD_HASH = hashlib.sha256("admin888".encode()).hexdigest()

def load_json(path, default=None):
    if default is None:
        default = {}
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def sha256(s):
    return hashlib.sha256(s.encode()).hexdigest()

def sidebar_bg(side_bg):
    st.markdown(
        f"""
        <style>
        [data-testid="stSidebar"] > div:first-child {{
            background: url(data:image/jpeg;base64,{base64.b64encode(open(side_bg, "rb").read()).decode()});
            background-size: cover; background-position: center;
        }}
        .stApp > header + div {{ background: rgba(255,255,255,0.82); border-radius: 12px; padding: 20px; }}
        [data-testid="stSidebar"] * {{ color: #111 !important; }}
        </style>
        """,
        unsafe_allow_html=True,
    )

def main_bg(main_bg):
    st.markdown(
        f"""
        <style>
        .stApp {{
            background: url(data:image/jpeg;base64,{base64.b64encode(open(main_bg, "rb").read()).decode()});
            background-size: cover; background-position: center; background-attachment: fixed;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )

try:
    sidebar_bg("bg.jpg")
    main_bg("bg.jpg")
except Exception:
    pass

# ================== 模型 ==================
CLASS_NAMES = ["Folding marks", "Grain off", "Growth marks",
               "loose grains", "non defective", "pinhole"]
WEIGHT_PATH = "outputs/vgg16_best.pth"
MODEL_VERSION = "dev"

@st.cache_resource
def load_model():
    model = models.vgg16(weights=None)
    model.classifier[6] = nn.Linear(4096, 6)
    try:
        model.load_state_dict(torch.load(WEIGHT_PATH, map_location="cpu"))
        st.success(f"已加载权重：{WEIGHT_PATH}")
    except Exception as e:
        st.warning(f"未找到权重 {WEIGHT_PATH}，当前为随机权重演示。({e})")
    model.eval()
    return model

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def predict(model, img):
    x = tf(img).unsqueeze(0)
    with torch.no_grad():
        prob = torch.softmax(model(x), dim=1)[0]
    top3_val, top3_idx = torch.topk(prob, 3)
    return top3_idx, top3_val, x

def make_cam(model, x, target_idx):
    try:
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
        cam = GradCAM(model=model, target_layers=[model.features[-1]])
        targets = [ClassifierOutputTarget(int(target_idx))]
        return cam(input_tensor=x, targets=targets)[0]
    except Exception:
        return None

# ================== 状态 ==================
for k, v in [("logged_in", False), ("username", ""), ("role", "user"),
             ("count", 0), ("show_welcome", False), ("show_qr_d", False),
             ("charged_files", set()), ("last_result", None),
             ("session_id", str(uuid.uuid4()))]:
    if k not in st.session_state:
        st.session_state[k] = v

if not st.session_state.logged_in:
    qp = st.query_params
    if "u" in qp and "r" in qp:
        st.session_state.logged_in = True
        st.session_state.username = qp["u"]
        st.session_state.role = qp["r"]

def get_user(u):
    users = load_json(USER_FILE)
    d = users.get(u, {})
    if not isinstance(d, dict):
        return {"pwd": str(d), "phone": "", "email": "", "reg_time": "",
                "points": 0, "vip": False, "login_count": 0, "avatar": ""}
    d.setdefault("points", 0)
    d.setdefault("vip", False)
    d.setdefault("login_count", 0)
    d.setdefault("avatar", "")
    return d

def save_user(u, d):
    users = load_json(USER_FILE)
    users[u] = d
    save_json(USER_FILE, users)

def add_earning(user, cost, cls, filename):
    logs = load_json(EARN_FILE, [])
    logs.append({"user": user, "cost": cost, "pred": cls, "file": filename,
                 "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")})
    save_json(EARN_FILE, logs)

def add_chat(user, msg, sender):
    logs = load_json(CHAT_FILE, [])
    logs.append({"user": user, "sender": sender, "msg": msg,
                 "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")})
    save_json(CHAT_FILE, logs)

def chat_users():
    logs = load_json(CHAT_FILE, [])
    us = []
    for c in logs:
        if c.get("user") not in us:
            us.append(c.get("user"))
    return us

def charge_once(cur, filename, cost, cls):
    key = f"{cur}:{filename}"
    if key in st.session_state.charged_files:
        return False, 0
    ud2 = get_user(cur)
    if ud2.get("points", 0) < cost:
        return False, 0
    ud2["points"] = ud2.get("points", 0) - cost
    save_user(cur, ud2)
    add_earning(cur, cost, cls, filename)
    st.session_state.charged_files.add(key)
    return True, cost

def is_valid_pwd(p):
    return len(p) > 6 and any(c.isdigit() for c in p) and any(c.isalpha() for c in p)

def user_rank(u):
    users = load_json(USER_FILE)
    keys = list(users.keys())
    return (keys.index(u) + 1) if u in keys else 0, len(keys)

def set_login(u, role):
    st.session_state.logged_in = True
    st.session_state.username = u
    st.session_state.role = role
    st.query_params["u"] = u
    st.query_params["r"] = role

def do_logout():
    if st.session_state.role == "dev":
        sess = load_json(DEV_SESSION_FILE)
        if sess.get("session_id") == st.session_state.session_id:
            save_json(DEV_SESSION_FILE, {})
    st.session_state.logged_in = False
    st.session_state.username = ""
    st.session_state.role = "user"
    st.session_state.charged_files = set()
    st.query_params.clear()
    st.rerun()

# ================== 弹窗 ==================
@st.dialog("积分充值")
def dialog_recharge():
    st.write("1元 = 10积分；自定义金额，到账 = 金额×10")
    amount = st.number_input("充值金额（元）", min_value=1, max_value=1000, step=1, key="pay_amt_d")
    way = st.radio("支付方式", ["微信支付", "支付宝"], horizontal=True, key="pay_way_d")
    if st.button("生成收款码", key="gen_qr_d"):
        st.session_state["show_qr_d"] = True
    if st.session_state.get("show_qr_d"):
        st.markdown(f"### 请使用 {way} 扫码支付 {amount} 元")
        st.code(f"模拟{way}收款码：金额{amount}元 → 积分{amount*10}")
        if st.button("我已完成支付", key="paid_d"):
            add = int(amount) * 10
            ud2 = get_user(st.session_state.username)
            ud2["points"] = ud2.get("points", 0) + add
            save_user(st.session_state.username, ud2)
            rlogs = load_json(RECHARGE_FILE, [])
            rlogs.append({"user": st.session_state.username, "amount": amount, "way": way,
                          "points": add, "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")})
            save_json(RECHARGE_FILE, rlogs)
            st.session_state["show_qr_d"] = False
            st.success(f"支付成功，积分 +{add}")
            st.rerun()

@st.dialog("开通/续费 VIP 会员")
def dialog_vip():
    st.write("会员识别一次仅扣18积分（普通用户20）")
    st.write("价格：10元/月（模拟支付）")
    if st.button("确认开通/续费（10元）", key="confirm_vip_d"):
        ud2 = get_user(st.session_state.username)
        ud2["vip"] = True
        save_user(st.session_state.username, ud2)
        rlogs = load_json(RECHARGE_FILE, [])
        rlogs.append({"user": st.session_state.username, "amount": 10, "way": "会员充值",
                      "points": 0, "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")})
        save_json(RECHARGE_FILE, rlogs)
        st.success("会员开通成功，识别一次18积分")
        st.rerun()

# ================== 聊天窗口（带头像+名字） ==================
def chat_html(logs, user, viewer):
    avatar_file = os.path.join(AVATAR_DIR, f"{user}.png")
    if os.path.exists(avatar_file):
        with open(avatar_file, "rb") as f:
            avatar_b64 = base64.b64encode(f.read()).decode()
        avatar_html = f"<img src='data:image/png;base64,{avatar_b64}' style='width:30px;height:30px;border-radius:50%;vertical-align:middle;margin:0 6px;'>"
    else:
        avatar_html = "<span style='display:inline-block;width:30px;height:30px;border-radius:50%;background:#ccc;text-align:center;line-height:30px;margin:0 6px;'>👤</span>"

    dev_avatar_html = "<span style='display:inline-block;width:30px;height:30px;border-radius:50%;background:#7ab8ff;text-align:center;line-height:30px;margin:0 6px;'>🤖</span>"

    html = "<div style='max-height:350px;overflow-y:auto;padding:10px;background:#f7f7f7;border-radius:10px;'>"
    for c in logs:
        if c.get("user") != user:
            continue
        msg = c.get("msg", "").replace("<", "&lt;").replace(">", "&gt;")
        sender = c.get("sender")
        if sender == viewer:
            # 自己靠右
            if viewer == "user":
                html += f"<div style='text-align:right;margin:8px 0;'>{avatar_html}<b>{user}</b> <span style='display:inline-block;background:#95ec69;padding:8px 12px;border-radius:10px;'>{msg}</span></div>"
            else:
                html += f"<div style='text-align:right;margin:8px 0;'>{dev_avatar_html}<b>客服-开发者</b> <span style='display:inline-block;background:#95ec69;padding:8px 12px;border-radius:10px;'>{msg}</span></div>"
        else:
            # 对方靠左
            if viewer == "user":
                html += f"<div style='text-align:left;margin:8px 0;'>{dev_avatar_html}<b>客服-开发者</b> <span style='display:inline-block;background:#ffffff;border:1px solid #ddd;padding:8px 12px;border-radius:10px;'>{msg}</span></div>"
            else:
                html += f"<div style='text-align:left;margin:8px 0;'>{avatar_html}<b>{user}</b> <span style='display:inline-block;background:#ffffff;border:1px solid #ddd;padding:8px 12px;border-radius:10px;'>{msg}</span></div>"
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)

@st.dialog("人工客服")
def dialog_chat_user():
    cur = st.session_state.username
    logs = load_json(CHAT_FILE, [])
    chat_html(logs, cur, "user")
    msg = st.chat_input("输入消息，按回车发送")
    if msg:
        add_chat(cur, msg.strip(), "user")
        st.rerun()

@st.dialog("客服回复")
def dialog_chat_dev(user):
    logs = load_json(CHAT_FILE, [])
    chat_html(logs, user, "dev")
    msg = st.chat_input("回复内容，按回车发送")
    if msg:
        add_chat(user, msg.strip(), "dev")
        st.rerun()

# ================== 登录/注册 ==================
if not st.session_state.logged_in:
    st.title("皮革瑕疵识别系统 - 欢迎")
    role_tab = st.radio("请选择身份入口", ["普通用户", "开发者"], horizontal=True)

    if role_tab == "开发者":
        st.subheader("开发者后台登录")
        dev_pwd = st.text_input("开发者密码", type="password", key="dev_pwd_entry")
        if st.button("进入开发者后台"):
            if sha256(dev_pwd) == DEV_PWD_HASH:
                sess = load_json(DEV_SESSION_FILE)
                if sess.get("session_id") and sess.get("session_id") != st.session_state.session_id:
                    st.error("当前已有开发者在其他设备登录，请先退出。")
                else:
                    save_json(DEV_SESSION_FILE, {"session_id": st.session_state.session_id})
                    set_login("开发者", "dev")
                    st.rerun()
            else:
                st.error("开发者密码错误")
    else:
        main_tab_login, main_tab_reg = st.tabs(["登录", "注册"])
        with main_tab_login:
            sub_login, sub_sms, sub_email, sub_forget = st.tabs(
                ["密码登录", "手机验证码登录", "邮箱登录", "忘记密码"]
            )
            with sub_login:
                u = st.text_input("用户名", key="login_u")
                p = st.text_input("密码", type="password", key="login_p")
                if st.button("登录", key="btn_login"):
                    users = load_json(USER_FILE)
                    if u in users:
                        ud = get_user(u)
                        if ud.get("pwd") == sha256(p):
                            set_login(u, "user")
                            ud["login_count"] = ud.get("login_count", 0) + 1
                            save_user(u, ud)
                            if ud["login_count"] == 1:
                                st.session_state.show_welcome = True
                            logs = load_json(LOG_FILE)
                            logs.setdefault(u, []).append(
                                {"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                 "way": "密码登录"})
                            save_json(LOG_FILE, logs)
                            st.rerun()
                        else:
                            st.error("密码错误")
                    else:
                        st.warning("该用户尚未注册，是新用户")
            with sub_sms:
                phone = st.text_input("手机号", key="sms_phone")
                if st.button("发送验证码", key="btn_send_sms"):
                    code = str(random.randint(100000, 999999))
                    codes = load_json(CODE_FILE)
                    codes[phone] = code
                    save_json(CODE_FILE, codes)
                    st.info(f"模拟短信验证码：{code}")
                code_in = st.text_input("输入验证码", key="sms_code")
                if st.button("验证码登录", key="btn_sms_login"):
                    codes = load_json(CODE_FILE)
                    if codes.get(phone) == code_in:
                        users = load_json(USER_FILE)
                        found = next((k for k, v in users.items()
                                      if isinstance(v, dict) and v.get("phone") == phone), None)
                        if found:
                            set_login(found, "user")
                            ud = get_user(found)
                            ud["login_count"] = ud.get("login_count", 0) + 1
                            save_user(found, ud)
                            if ud["login_count"] == 1:
                                st.session_state.show_welcome = True
                            logs = load_json(LOG_FILE)
                            logs.setdefault(found, []).append(
                                {"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                 "way": "验证码登录"})
                            save_json(LOG_FILE, logs)
                            st.rerun()
                        else:
                            st.error("该手机号未注册")
                    else:
                        st.error("验证码错误")
            with sub_email:
                email = st.text_input("邮箱", key="email_in")
                if st.button("发送邮箱验证码", key="btn_send_email"):
                    code = str(random.randint(100000, 999999))
                    codes = load_json(CODE_FILE)
                    codes[email] = code
                    save_json(CODE_FILE, codes)
                    st.info(f"模拟邮箱验证码：{code}")
                ecode = st.text_input("输入邮箱验证码", key="email_code")
                if st.button("邮箱登录", key="btn_email_login"):
                    codes = load_json(CODE_FILE)
                    if codes.get(email) == ecode:
                        users = load_json(USER_FILE)
                        found = next((k for k, v in users.items()
                                      if isinstance(v, dict) and v.get("email") == email), None)
                        if found:
                            set_login(found, "user")
                            ud = get_user(found)
                            ud["login_count"] = ud.get("login_count", 0) + 1
                            save_user(found, ud)
                            if ud["login_count"] == 1:
                                st.session_state.show_welcome = True
                            logs = load_json(LOG_FILE)
                            logs.setdefault(found, []).append(
                                {"time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                 "way": "邮箱登录"})
                            save_json(LOG_FILE, logs)
                            st.rerun()
                        else:
                            st.error("该邮箱未注册")
                    else:
                        st.error("验证码错误")
            with sub_forget:
                fu = st.text_input("用户名", key="forget_u")
                fphone = st.text_input("注册手机号", key="forget_phone")
                fnew = st.text_input("新密码", type="password", key="forget_new")
                if st.button("重置密码", key="btn_reset"):
                    users = load_json(USER_FILE)
                    if fu in users and isinstance(users[fu], dict) and users[fu].get("phone") == fphone:
                        if is_valid_pwd(fnew):
                            ud = get_user(fu)
                            ud["pwd"] = sha256(fnew)
                            save_user(fu, ud)
                            st.success("密码已重置，请去登录")
                        else:
                            st.error("新密码必须大于6位，且包含字母和数字")
                    else:
                        st.error("用户名或手机号不匹配")

        with main_tab_reg:
            st.subheader("新用户注册")
            ru = st.text_input("用户名（名字）", key="reg_u")
            rp = st.text_input("密码", type="password", key="reg_p")
            rphone = st.text_input("手机号", key="reg_phone")
            remail = st.text_input("邮箱（可选）", key="reg_email")
            if "reg_code" not in st.session_state:
                st.session_state.reg_code = str(random.randint(1000, 9999))
            cap_code = st.session_state.reg_code
            st.info(f"模拟手机验证码（防机器注册）：{cap_code}")
            cap_in = st.text_input("请输入上面4位验证码", key="cap_in")
            if st.button("注册", key="btn_register"):
                users = load_json(USER_FILE)
                if not ru or not rp or not rphone:
                    st.warning("用户名、密码、手机号都不能为空")
                elif ru in users:
                    st.warning("用户名已存在")
                elif not is_valid_pwd(rp):
                    st.error("密码必须大于6位，且同时包含字母和数字")
                elif cap_in != cap_code:
                    st.error("验证码错误")
                else:
                    users[ru] = {
                        "pwd": sha256(rp), "phone": rphone, "email": remail,
                        "reg_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "points": 200, "vip": False, "login_count": 0, "avatar": "",
                    }
                    save_json(USER_FILE, users)
                    st.success("注册成功！赠送200积分（普通用户）。")
                    st.session_state.reg_code = str(random.randint(1000, 9999))
                    st.rerun()
    st.stop()

# ================== 开发者后台 ==================
if st.session_state.role == "dev":
    sess = load_json(DEV_SESSION_FILE)
    if sess.get("session_id") and sess.get("session_id") != st.session_state.session_id:
        st.error("当前已有开发者在其他设备登录，已强制退出。")
        do_logout()
        st.stop()

    st.title("开发者后台")
    st.caption("仅开发者可见，普通用户不可见")

    users = load_json(USER_FILE)
    st.subheader("一、新注册用户")
    rows = []
    for k, v in users.items():
        if isinstance(v, dict):
            rows.append({"用户名": k, "手机号": v.get("phone", ""),
                         "邮箱": v.get("email", ""), "注册时间": v.get("reg_time", ""),
                         "积分": v.get("points", 0), "登录次数": v.get("login_count", 0),
                         "会员": "VIP" if v.get("vip") else "普通",
                         "头像": v.get("avatar", "默认")})
    st.dataframe(pd.DataFrame(rows), use_container_width=True)

    logs = load_json(LOG_FILE)
    st.subheader("二、登录记录")
    lrows = []
    for u, times in logs.items():
        for t in times:
            if isinstance(t, dict):
                lrows.append({"用户名": u, "登录时间": t.get("time", ""),
                              "登录方式": t.get("way", "")})
    st.dataframe(pd.DataFrame(lrows), use_container_width=True)

    rlogs = load_json(RECHARGE_FILE, [])
    st.subheader("三、充值记录")
    st.dataframe(pd.DataFrame(rlogs), use_container_width=True)

    elogs = load_json(EARN_FILE, [])
    total_earn = sum(e.get("cost", 0) for e in elogs)
    st.subheader(f"四、开发者总收益：{total_earn} 积分")
    if elogs:
        st.dataframe(pd.DataFrame(elogs[::-1]), use_container_width=True)
    else:
        st.write("暂无收益记录")

    st.subheader("五、人工客服")
    chat_u_list = chat_users()
    if chat_u_list:
        sel_user = st.selectbox("选择用户", chat_u_list, key="dev_chat_sel")
        if st.button("打开聊天窗口", key="open_dev_chat"):
            dialog_chat_dev(sel_user)
    else:
        st.write("暂无客服消息")

    if st.button("退出开发者后台"):
        do_logout()
    st.stop()

# ================== 普通用户主界面 ==================
cur = st.session_state.username
ud = get_user(cur)
rank, total = user_rank(cur)

if st.session_state.get("show_welcome", False):
    st.success("🎉 新用户注册成功！系统已赠送您 200 积分，欢迎使用！")
    st.session_state.show_welcome = False

vip_text = f"尊贵的 {cur} VIP用户" if ud.get("vip") else f"{cur} 普通用户"
vip_color = "linear-gradient(45deg,#f6d365,#fda085)" if ud.get("vip") else "#e8e8e8"

sp, col_vip, col_point = st.columns([6.5, 2.5, 1.8])
with col_vip:
    st.markdown(
        f"<div style='background:{vip_color};color:#111;padding:8px 12px;"
        f"border-radius:20px;font-weight:bold;text-align:center;"
        f"white-space:nowrap;overflow:hidden;text-overflow:ellipsis;'>{vip_text}</div>",
        unsafe_allow_html=True,
    )
with col_point:
    if st.button(f"积分：{ud.get('points', 0)}  ＋", key="btn_plus_recharge"):
        dialog_recharge()

with st.sidebar:
    try:
        c1, c2, c3 = st.columns([0.3, 0.8, 0.2])
        with c2:
            st.image(Image.open("logo.jpg"), use_container_width=True)
    except Exception:
        st.write("Logo未找到")

    av_path = os.path.join(AVATAR_DIR, f"{cur}.png")
    if os.path.exists(av_path):
        st.image(Image.open(av_path), width=80, caption="我的头像")
    else:
        st.write("（默认头像）")
    avatar_file = st.file_uploader("上传头像", type=["png", "jpg", "jpeg"], key="avatar_up")
    if avatar_file is not None:
        Image.open(avatar_file).save(av_path)
        ud["avatar"] = f"{cur}.png"
        save_user(cur, ud)
        st.success("头像已更新")
        st.rerun()

    vip_text_side = f"尊贵的 {cur} VIP用户" if ud.get("vip") else f"{cur} 普通用户"
    st.success(vip_text_side)
    st.caption(f"您是第 {rank} 位用户，共 {total} 位")
    st.caption(f"登录次数：{ud.get('login_count', 0)}")
    st.caption(f"系统时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    if st.button("人工客服", key="btn_chat"):
        dialog_chat_user()

    with st.expander("关于本系统"):
        st.write("基于VGG16的皮革瑕疵识别系统，支持单张/批量上传、Top3展示、CAM热力图。")
    st.divider()
    st.write(f"当前模型版本：{MODEL_VERSION}")

    if st.button("开通会员（10元/月）", key="btn_sidebar_vip"):
        dialog_vip()

    with st.expander("修改密码"):
        old_p = st.text_input("原密码", type="password", key="chg_old")
        new_p = st.text_input("新密码", type="password", key="chg_new")
        if st.button("确认修改", key="btn_chg"):
            if ud.get("pwd") == sha256(old_p):
                if is_valid_pwd(new_p):
                    ud["pwd"] = sha256(new_p)
                    save_user(cur, ud)
                    st.success("密码已修改")
                else:
                    st.error("新密码必须大于6位，且包含字母和数字")
            else:
                st.error("原密码错误")

    if st.button("退出登录"):
        do_logout()

col_a, col_b, col_c = st.columns(3)
col_a.metric("当前用户", cur)
col_b.metric("本次识别次数", st.session_state.count)
col_c.metric("剩余积分", ud.get("points", 0))

st.info("公告：本系统基于 VGG16 模型，上传皮革图片即可识别 6 类瑕疵。普通用户识别一次扣20积分，VIP会员扣18积分。")

st.header("皮革瑕疵检测识别系统", divider="rainbow")
st.caption("该系统由智能WEB应用工程师制作")
st.markdown(":red[VGG16] :orange[皮革瑕疵] :green[识别系统] :blue[上传图片] :rainbow[自动识别]")

tab1, tab2, tab3 = st.tabs(["图片识别", "系统介绍", "使用说明"])

with tab1:
    uploaded = st.file_uploader("上传皮革图片（jpg/png）", type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        key = f"{cur}:{uploaded.name}"
        if key not in st.session_state.charged_files:
            if ud.get("points", 0) < 18:
                st.error("积分不足，请先充值")
                st.stop()
            try:
                img = Image.open(uploaded).convert("RGB")
            except Exception:
                st.error("文件不是有效图片，请重新上传")
                st.stop()

            model = load_model()
            top3_idx, top3_val, x = predict(model, img)

            cost = 18 if ud.get("vip") else 20
            ok, charged = charge_once(cur, uploaded.name, cost, CLASS_NAMES[int(top3_idx[0])])
            if not ok:
                st.error("积分不足")
                st.stop()
            st.session_state.count += 1

            st.session_state.last_result = {
                "pred": CLASS_NAMES[int(top3_idx[0])],
                "conf": float(top3_val[0]),
                "top3": [(CLASS_NAMES[int(i)], float(v)) for i, v in zip(top3_idx, top3_val)],
                "img": img, "x": x, "cost": charged,
            }
            st.rerun()

        res = st.session_state.last_result
        if res is not None:
            col1, col2 = st.columns(2)
            with col1:
                st.image(res["img"], caption="上传的图片", use_container_width=True)
            with col2:
                st.subheader("预测结果")
                st.write(f"**{res['pred']}**")
                st.progress(res["conf"])
                st.write(f"置信度：{res['conf']:.2%}")
                if res["conf"] < 0.6:
                    st.warning("置信度低于60%，结果仅供参考")
                st.write("Top3：")
                for name, v in res["top3"]:
                    st.write(f"- {name}：{v:.2%}")
            st.success(f"识别完成，本次消耗 {res['cost']} 积分")

    st.divider()
    st.subheader("批量上传")
    batch = st.file_uploader("一次上传多张", type=["jpg", "jpeg", "png"],
                             accept_multiple_files=True, key="batch")
    if batch:
        model = load_model()
        results = []
        total_b = len(batch)
        progress = st.progress(0)
        for i, f in enumerate(batch):
            key = f"{cur}:{f.name}"
            if key in st.session_state.charged_files:
                continue
            cost = 18 if ud.get("vip") else 20
            if ud.get("points", 0) < cost:
                results.append((f.name, "积分不足", 0.0))
                continue
            try:
                img = Image.open(f).convert("RGB")
            except Exception:
                results.append((f.name, "无效图片", 0.0))
                continue
            top3_idx, top3_val, _ = predict(model, img)
            ok, charged = charge_once(cur, f.name, cost, CLASS_NAMES[int(top3_idx[0])])
            if ok:
                results.append((f.name, CLASS_NAMES[int(top3_idx[0])], float(top3_val[0])))
                st.session_state.count += 1
            progress.progress((i + 1) / total_b)
        if results:
            st.write("批量结果：")
            for name, cls, conf in results:
                st.write(f"- {name} → {cls}（{conf:.2%}）")
            df_res = pd.DataFrame(results, columns=["文件名", "预测类别", "置信度"])
            st.download_button("下载批量结果CSV", df_res.to_csv(index=False).encode("utf-8"),
                               "batch_result.csv", "text/csv")
        else:
            st.info("这些图之前已识别扣过积分，未重复扣费")

    st.divider()
    st.subheader("历史识别记录")
    hist = load_json(HIST_FILE, [])
    if hist:
        df_hist = pd.DataFrame(hist[::-1])
        st.dataframe(df_hist, use_container_width=True)
        if st.button("清空历史记录"):
            save_json(HIST_FILE, [])
            st.rerun()
    else:
        st.write("暂无记录")

with tab2:
    st.write("### 系统介绍")
    st.write("- 数据集：6类，每类600张")
    st.write("- 模型：VGG16")
    st.write("- 功能：单张、Top3、CAM、批量、积分、会员、充值")

with tab3:
    st.write("### 使用说明")
    st.write("1. 注册送200积分（普通用户）")
    st.write("2. 识别扣积分（会员18，普通20）")
    st.write("3. 右上角点积分＋弹充值窗")
    st.write("4. 侧边栏点开通会员弹会员窗")
    st.write("5. 侧边栏可改密码、退出登录")