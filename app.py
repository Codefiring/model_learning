import streamlit as st
import torch

from models import build_model
from trainer import TrainConfig, build_optimizer, extract_parameters, train_steps


st.set_page_config(
    page_title="神经网络结构与参数可视化 (BP / CNN / RNN)",
    layout="wide",
)


def init_session_state():
    if "model" not in st.session_state:
        st.session_state.model = None
    if "optimizer" not in st.session_state:
        st.session_state.optimizer = None
    if "cfg" not in st.session_state:
        st.session_state.cfg = None
    if "global_step" not in st.session_state:
        st.session_state.global_step = 0
    if "last_loss" not in st.session_state:
        st.session_state.last_loss = None


def reset_model(model_type: str, lr: float, batch_size: int, steps_per_run: int):
    cfg = TrainConfig(
        model_type=model_type,
        lr=lr,
        batch_size=batch_size,
        steps_per_run=steps_per_run,
        device="cpu",
    )
    model = build_model(model_type).to(cfg.device)
    optimizer = build_optimizer(model, cfg.lr)

    st.session_state.model = model
    st.session_state.optimizer = optimizer
    st.session_state.cfg = cfg
    st.session_state.global_step = 0
    st.session_state.last_loss = None


def ensure_model_initialized(model_type: str, lr: float, batch_size: int, steps_per_run: int):
    if st.session_state.model is None:
        reset_model(model_type, lr, batch_size, steps_per_run)


def main():
    init_session_state()

    st.title("神经网络结构与参数可视化")
    st.markdown("**BP / CNN / RNN 网络结构展示与参数动态更新演示**")

    with st.sidebar:
        st.header("配置")
        model_type = st.selectbox(
            "选择网络类型",
            options=["BP", "CNN", "RNN"],
            index=0,
            help="BP=多层感知机；CNN=卷积网络；RNN=循环神经网络",
        )

        lr = st.number_input("学习率 (lr)", min_value=1e-4, max_value=1.0, value=1e-2, step=1e-3, format="%.4f")
        batch_size = st.number_input("批大小 (batch_size)", min_value=1, max_value=256, value=16, step=1)
        steps_per_run = st.number_input("每次运行的训练步数", min_value=1, max_value=1000, value=10, step=1)

        st.markdown("---")
        if st.button("重置模型", use_container_width=True):
            reset_model(model_type.lower(), float(lr), int(batch_size), int(steps_per_run))
            st.success("模型已重置。")

    ensure_model_initialized(model_type.lower(), float(lr), int(batch_size), int(steps_per_run))

    col_left, col_right = st.columns([2, 3])

    with col_left:
        st.subheader("训练控制")

        st.write(
            "点击 **运行若干步** 按钮执行训练，并在右侧查看参数更新。"
            "你可以多次点击该按钮来持续训练；随时点击 **重置模型** 重新开始。"
        )

        if st.button("运行若干步", type="primary", use_container_width=True):
            if st.session_state.model is None or st.session_state.optimizer is None:
                st.error("模型尚未初始化，请先点击左侧的『重置模型』。")
            else:
                loss = train_steps(
                    st.session_state.model,
                    st.session_state.optimizer,
                    st.session_state.cfg,
                    int(st.session_state.cfg.steps_per_run),
                )
                st.session_state.global_step += int(st.session_state.cfg.steps_per_run)
                st.session_state.last_loss = loss
                st.success(f"已完成 {st.session_state.cfg.steps_per_run} 步训练。")

        st.markdown("---")
        st.subheader("当前训练状态")
        st.write(f"**模型类型**: `{st.session_state.cfg.model_type.upper()}`")
        st.write(f"**全局步数 (总训练步数)**: `{st.session_state.global_step}`")
        st.write(f"**学习率**: `{st.session_state.cfg.lr}`")
        st.write(f"**批大小**: `{st.session_state.cfg.batch_size}`")
        st.write(f"**每次运行的步数**: `{st.session_state.cfg.steps_per_run}`")

        if st.session_state.last_loss is not None:
            st.write(f"**最近一次训练的 loss**: `{st.session_state.last_loss:.4f}`")

    with col_right:
        st.subheader("网络参数（按层展示）")
        if st.session_state.model is None:
            st.info("模型尚未初始化，请在左侧配置完成后点击『重置模型』。")
            return

        params_info = extract_parameters(st.session_state.model, max_values=10)

        for p in params_info:
            with st.expander(f"{p['name']}  |  shape={p['shape']}"):
                preview_values = p["values_preview"]
                st.code(
                    f"shape = {p['shape']}\n"
                    f"values (前 {len(preview_values)} 个展平元素):\n"
                    f"{preview_values}",
                    language="python",
                )

        st.markdown("---")
        st.subheader("提示")
        st.markdown(
            "- 每次点击 **运行若干步**，右侧参数会反映新的网络状态。\n"
            "- 你可以在侧边栏修改学习率、批大小、每次运行步数，然后点击 **重置模型** 重新开始训练。\n"
            "- 若想进一步可视化每层的 **激活值 / 特征图**，可在模型中注册 forward hook 并在这里展示。"
        )


if __name__ == "__main__":
    # 避免 Streamlit 在多次重载时重复执行不必要的逻辑，这里只做直接运行保护
    main()



