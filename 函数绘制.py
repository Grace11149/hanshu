import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from sympy import sympify, symbols, lambdify, sin, cos, tan, diff, Piecewise, sqrt, pi, E
from sympy.parsing.sympy_parser import parse_expr, standard_transformations, implicit_multiplication_application, \
    function_exponentiation
from io import BytesIO
from scipy.optimize import fsolve
from mpl_toolkits.mplot3d import Axes3D

# 初始化session_state
if "functions" not in st.session_state:
    st.session_state.functions = [None] * 5
if "colors" not in st.session_state:
    st.session_state.colors = ["#2c3e50"] * 5
if "show_deriv" not in st.session_state:
    st.session_state.show_deriv = [False] * 5
if "show_second_deriv" not in st.session_state:
    st.session_state.show_second_deriv = [False] * 5  # 二阶导开关


def parse_natural_language(prompt):
    transformations = (
            standard_transformations +
            (implicit_multiplication_application, function_exponentiation)
    )
    try:
        prompt_clean = prompt.replace(" ", "").replace("ins", "sin").replace("√", "sqrt")  # 替换√为sqrt
        if "y=" in prompt_clean:
            func_str = prompt_clean.split("y=")[1].split("的")[0]
        else:
            func_str = prompt_clean.split("绘制")[-1].split("画")[-1]

        x = symbols('x')
        # 显式导入无理数相关函数/常量
        func = parse_expr(
            func_str,
            transformations=transformations,
            local_dict={"sin": sin, "cos": cos, "tan": tan, "ln": np.log, "exp": np.exp,
                        "sqrt": sqrt, "pi": pi, "e": E, "x": x}
        )
        return func
    except Exception as e:
        st.error(f"解析失败：{str(e)}")
        return None


def find_intersections(funcs, x_start, x_end, num_points=1000):
    x = symbols('x')
    intersections = []
    x_vals = np.linspace(x_start, x_end, num_points)

    for i in range(len(funcs)):
        for j in range(i + 1, len(funcs)):
            f1 = funcs[i]
            f2 = funcs[j]
            eq = lambdify(x, f1 - f2, modules='numpy')
            for val in x_vals[:-1]:
                if np.sign(eq(val)) != np.sign(eq(x_vals[x_vals.tolist().index(val) + 1])):
                    root = fsolve(eq, val)[0]
                    if not any(np.isclose(root, p[0]) for p in intersections):
                        y_val = lambdify(x, f1, modules='numpy')(root)
                        intersections.append((root, y_val, i + 1, j + 1))
    return intersections


def find_deriv_extrema(func, x_start, x_end, num_points=1000):
    x = symbols('x')
    deriv_func = diff(func, x)
    second_deriv = diff(deriv_func, x)
    if second_deriv == 0:
        return []

    eq = lambdify(x, second_deriv, modules='numpy')
    x_vals = np.linspace(x_start, x_end, num_points)
    extrema = []

    for val in x_vals[:-1]:
        if np.sign(eq(val)) != np.sign(eq(x_vals[x_vals.tolist().index(val) + 1])):
            root = fsolve(eq, val)[0]
            if not any(np.isclose(root, p[0]) for p in extrema):
                deriv_val = lambdify(x, deriv_func, modules='numpy')(root)
                extrema.append((root, deriv_val))
    return extrema


def plot_2d_functions(functions, show_deriv, show_second_deriv, x_start, x_end, same_axis, colors):
    valid_funcs = [f for f in functions if f is not None]
    if not valid_funcs:
        st.warning("没有可绘制的函数")
        return None

    x = symbols('x')
    num_points = 1000
    x_vals = np.linspace(x_start, x_end, num_points)
    all_plots = []
    deriv_extrema_dict = {}

    for i, func in enumerate(valid_funcs):
        # 原函数：支持无理数
        func_np = lambdify(x, func, modules=['numpy', {'sqrt': np.sqrt, 'pi': np.pi, 'e': np.e}])
        y_func = [func_np(val) for val in x_vals]
        all_plots.append((y_func, colors[i], f"函数{i + 1}: y={func}"))

        # 一阶导：支持无理数
        if show_deriv[i]:
            deriv_func = diff(func, x)
            deriv_np = lambdify(x, deriv_func, modules=['numpy', {'sqrt': np.sqrt, 'pi': np.pi, 'e': np.e}])
            y_deriv = [deriv_np(val) for val in x_vals]
            all_plots.append((y_deriv, "#ff7f0e", f"函数{i + 1}的一阶导: y={deriv_func}"))
            deriv_extrema_dict[i + 1] = find_deriv_extrema(func, x_start, x_end)

        # 二阶导：支持无理数
        if show_second_deriv[i]:
            second_deriv_func = diff(func, x, 2)
            second_deriv_np = lambdify(x, second_deriv_func,
                                       modules=['numpy', {'sqrt': np.sqrt, 'pi': np.pi, 'e': np.e}])
            y_second_deriv = [second_deriv_np(val) for val in x_vals]
            all_plots.append((y_second_deriv, "#d62728", f"函数{i + 1}的二阶导: y={second_deriv_func}"))

    # 绘制逻辑
    fig, axs = plt.subplots(figsize=(8, 5)) if same_axis else plt.subplots(len(all_plots), 1,
                                                                           figsize=(8, 4 * len(all_plots)))
    if not same_axis and len(all_plots) == 1:
        axs = [axs]

    if same_axis:
        ax = axs
        for y_vals, color, label in all_plots:
            ax.plot(x_vals, y_vals, linewidth=2, color=color, label=label)

        # 标注函数交点
        intersections = find_intersections(valid_funcs, x_start, x_end)
        for (x_int, y_int, f1, f2) in intersections:
            ax.scatter(x_int, y_int, color='red', s=50, zorder=5)
            ax.annotate(f"交点({x_int:.2f}, {y_int:.2f})\n函数{f1}-{f2}",
                        (x_int, y_int), xytext=(5, 5), textcoords='offset points')

        # 标注一阶导极值点
        for func_idx, extrema_list in deriv_extrema_dict.items():
            for (x_ext, y_ext) in extrema_list:
                ax.scatter(x_ext, y_ext, color='purple', s=60, marker='*', zorder=6)
                ax.annotate(f"一阶导极值点\n({x_ext:.2f}, {y_ext:.2f})\n函数{func_idx}",
                            (x_ext, y_ext), xytext=(5, 10), textcoords='offset points')

        ax.set_title("2D函数+一/二阶导（含无理数支持）", fontsize=12)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.legend()
        ax.grid(True, alpha=0.3)
    else:
        for i, (y_vals, color, label, ax) in enumerate(
                zip([p[0] for p in all_plots], [p[1] for p in all_plots], [p[2] for p in all_plots], axs)):
            ax.plot(x_vals, y_vals, linewidth=2, color=color)
            ax.set_title(label, fontsize=10)
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.grid(True, alpha=0.3)
        plt.tight_layout()

    buf = BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight')
    buf.seek(0)
    st.pyplot(fig)
    return buf


def plot_3d_object(obj_type, params):
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')

    if obj_type == "球体":
        r = params.get("半径", 1)
        cx, cy, cz = params.get("球心", (0, 0, 0))
        u, v = np.mgrid[0:2 * np.pi:20j, 0:np.pi:10j]
        x = cx + r * np.cos(u) * np.sin(v)
        y = cy + r * np.sin(u) * np.sin(v)
        z = cz + r * np.cos(v)
        ax.plot_surface(x, y, z, color='#2c3e50', alpha=0.7)
        ax.set_title(f"球体（半径={r}，球心=({cx},{cy},{cz})）")

    elif obj_type == "立方体":
        a = params.get("边长", 2)
        cx, cy, cz = params.get("中心点", (0, 0, 0))
        x = [cx - a / 2, cx + a / 2, cx + a / 2, cx - a / 2, cx - a / 2, cx + a / 2, cx + a / 2, cx - a / 2]
        y = [cy - a / 2, cy - a / 2, cy + a / 2, cy + a / 2, cy - a / 2, cy - a / 2, cy + a / 2, cy + a / 2]
        z = [cz - a / 2, cz - a / 2, cz - a / 2, cz - a / 2, cz + a / 2, cz + a / 2, cz + a / 2, cz + a / 2]
        for i in [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [0, 3, 7, 4], [1, 2, 6, 5]]:
            ax.plot3D([x[j] for j in i], [y[j] for j in i], [z[j] for j in i], color='#ff7f0e')
        ax.set_title(f"立方体（边长={a}，中心点=({cx},{cy},{cz})）")

    elif obj_type == "3D函数曲面":
        func_str = params.get("函数表达式", "X**2 + Y**2")
        x_start, x_end = params.get("x范围", (-2, 2))
        y_start, y_end = params.get("y范围", (-2, 2))
        x = np.linspace(x_start, x_end, 50)
        y = np.linspace(y_start, y_end, 50)
        X, Y = np.meshgrid(x, y)
        try:
            # 3D曲面支持无理数（如sqrt(X)）
            Z = eval(func_str, {"X": X, "Y": Y, "sqrt": np.sqrt, "pi": np.pi, "e": np.e})
            ax.plot_surface(X, Y, Z, cmap='viridis', alpha=0.8)
            ax.set_title(f"3D曲面：z={func_str}")
        except Exception as e:
            st.error(f"3D函数解析失败：{str(e)}")
            return None

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    buf = BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight')
    buf.seek(0)
    st.pyplot(fig)
    return buf


# 页面布局
st.title("函数绘图工具（支持无理数）")
tab1, tab2 = st.tabs(["2D函数绘制", "3D立体绘制"])

with tab1:
    st.subheader("2D函数绘制（支持无理数、一/二阶导）")
    num_functions = st.number_input("选择函数数量", min_value=1, max_value=5, value=2, key="num_func_2d")

    for i in range(num_functions):
        st.write(f"### 函数{i + 1}")
        input_type = st.radio(f"函数{i + 1}输入方式", ["自然语言描述", "手动输入表达式"], key=f"type_{i}_2d")

        if input_type == "自然语言描述":
            prompt = st.text_input(f"函数{i + 1}描述", placeholder="例如：画y=√x的图像", key=f"prompt_{i}_2d")
            if st.button(f"解析函数{i + 1}", key=f"parse_{i}_2d"):
                func = parse_natural_language(prompt)
                if func:
                    st.session_state.functions[i] = func
                    st.success(f"函数{i + 1}解析完成：y={func}")
        else:
            expr = st.text_input(f"函数{i + 1}表达式", placeholder="例如：sqrt(x)、sin(pi*x)", key=f"expr_{i}_2d")
            if st.button(f"确认函数{i + 1}", key=f"confirm_{i}_2d"):
                try:
                    func = sympify(expr, local_dict={"sqrt": sqrt, "pi": pi, "e": E, "sin": sin})
                    st.session_state.functions[i] = func
                    st.success(f"函数{i + 1}确认完成：y={func}")
                except Exception as e:
                    st.error(f"解析失败：{str(e)}")

        st.session_state.colors[i] = st.color_picker(f"函数{i + 1}颜色", value=st.session_state.colors[i],
                                                     key=f"color_{i}_2d")
        st.session_state.show_deriv[i] = st.checkbox(f"显示函数{i + 1}的一阶导", key=f"deriv_{i}_2d")
        st.session_state.show_second_deriv[i] = st.checkbox(f"显示函数{i + 1}的二阶导", key=f"second_deriv_{i}_2d")

    st.subheader("2D绘制配置")
    x_start_2d = st.number_input("x起始值", value=0.0, key="x_start_2d")
    x_end_2d = st.number_input("x结束值", value=10.0, key="x_end_2d")
    same_axis_2d = st.checkbox("同一坐标轴绘制", value=True, key="same_axis_2d")

    if st.button("绘制2D函数"):
        selected_funcs = st.session_state.functions[:num_functions]
        selected_deriv = st.session_state.show_deriv[:num_functions]
        selected_second_deriv = st.session_state.show_second_deriv[:num_functions]
        if all(f is not None for f in selected_funcs):
            img_buf = plot_2d_functions(selected_funcs, selected_deriv, selected_second_deriv, x_start_2d, x_end_2d,
                                        same_axis_2d, st.session_state.colors)
            if img_buf:
                st.download_button("导出2D图像", data=img_buf, file_name="2D函数图.png", mime="image/png")
        else:
            st.warning(f"请先解析完{num_functions}个函数")

with tab2:
    st.subheader("3D立体绘制（支持无理数曲面）")
    obj_type = st.selectbox("选择3D对象类型", ["球体", "立方体", "3D函数曲面"], key="obj_type_3d")
    params = {}

    if obj_type == "球体":
        params["半径"] = st.number_input("球体半径", value=1.0, key="sphere_r")
        params["球心"] = (
            st.number_input("球心X坐标", value=0.0, key="sphere_cx"),
            st.number_input("球心Y坐标", value=0.0, key="sphere_cy"),
            st.number_input("球心Z坐标", value=0.0, key="sphere_cz")
        )

    elif obj_type == "立方体":
        params["边长"] = st.number_input("立方体边长", value=2.0, key="cube_a")
        params["中心点"] = (
            st.number_input("立方体中心X坐标", value=0.0, key="cube_cx"),
            st.number_input("立方体中心Y坐标", value=0.0, key="cube_cy"),
            st.number_input("立方体中心Z坐标", value=0.0, key="cube_cz")
        )

    elif obj_type == "3D函数曲面":
        params["函数表达式"] = st.text_input("3D函数（z关于X、Y）", placeholder="例如：sqrt(X**2 + Y**2)",
                                             key="3d_func_str")
        params["x范围"] = (
            st.number_input("x起始值", value=-2.0, key="3d_xs"),
            st.number_input("x结束值", value=2.0, key="3d_xe")
        )
        params["y范围"] = (
            st.number_input("y起始值", value=-2.0, key="3d_ys"),
            st.number_input("y结束值", value=2.0, key="3d_ye")
        )

    if st.button("绘制3D对象"):
        img_buf = plot_3d_object(obj_type, params)
        if img_buf:
            st.download_button("导出3D图像", data=img_buf, file_name=f"{obj_type}图.png", mime="image/png")