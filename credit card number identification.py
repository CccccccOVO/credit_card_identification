import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
import tkinter as tk
from tkinter import filedialog
from PIL import Image,ImageTk
#以下为打包代码，可随时取用
#pyinstaller -F --noconsole --add-data "cc_template.png;." "credit card number identification.py"

def get_resource(rel_path):
    # 判断当前是不是打包后的exe环境
    if hasattr(sys, "_MEIPASS"):
        # 打包后：取临时解压目录作为根路径
        base = sys._MEIPASS
    else:
        # 开发运行py：取当前代码文件所在文件夹作为根路径
        base = os.path.dirname(os.path.abspath(__file__))
    # 拼接基础路径 + 图片相对名 "cc template.png"
    return os.path.join(base, rel_path)
def credit_card_identification(img):
    data=np.fromfile(img,dtype=np.uint8)
    credit_card=cv2.imdecode(data,cv2.IMREAD_COLOR)#这两行是修改了读取图像的方法，以兼容含中文的路径
    credit_card=cv2.resize(credit_card,(753,452))#resize的顺序是w,h
    #因为我是根据第一张信用卡cc.png的尺寸来做的，所以之后的图像都需要resize成cc.png的尺寸
    template_path=get_resource("cc_template.png")
    data=np.fromfile(template_path,dtype=np.uint8)
    template=cv2.imdecode(data,cv2.IMREAD_COLOR)

    #确认信用卡类型
    FIRST_NUMBER={
        "1":"UNKNOWN",
        "2":"UNKNOWN",
        "3":"American Express",
        "4":"Visa",
        "5":"MasterCard",
        "6":"UnionPay",
        "7":"UNKNOWN",
        "8":"UNKNOWN",
        "9":"UNKNOWN",
        "0":"UNKNOWN"
    }

    #处理信用卡模板
    gray_tpl=cv2.cvtColor(template,cv2.COLOR_BGR2GRAY)
    _,binary_tpl=cv2.threshold(gray_tpl,10,255,cv2.THRESH_BINARY_INV)
    cnt_tpl,_=cv2.findContours(binary_tpl.copy(),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    #这边只需要找到模板数字的外轮廓，于是用RETR_EXTERNAL
    cv2.drawContours(binary_tpl,cnt_tpl,-1,(0,0,255),2)
    cnt_tpl=list(cnt_tpl)
    cnt_tpl.sort(key=lambda c:cv2.boundingRect(c)[0],reverse=False)
    #给轮廓排序，用排序函数sort；key：排序依据，reverse：是否降序
    #想从左到右排序，用轮廓的外接矩形的x坐标作为排序依据，外接矩形返回xywh，x是0，所以取[0]
    digits={}
    for i,c in enumerate(cnt_tpl):
        x,y,w,h=cv2.boundingRect(c)
        roi=binary_tpl[y:y+h,x:x+w]#取出模板中的数字
        roi=cv2.resize(roi,(57,88))#调整尺寸，注意resize参数的顺序是w,h，即宽57，高88
        digits[i]=roi#把数字依次存入字典

    #处理信用卡图像
    rect_kernel=cv2.getStructuringElement(cv2.MORPH_RECT,(12,12))
    sq_kernel=cv2.getStructuringElement(cv2.MORPH_RECT,(25,5))
    gray_cc=cv2.cvtColor(credit_card,cv2.COLOR_BGR2GRAY)
    tophat=cv2.morphologyEx(gray_cc,cv2.MORPH_TOPHAT,rect_kernel)#礼帽提取高亮部分
    gradX=cv2.Sobel(tophat,ddepth=cv2.CV_32F,dx=1,dy=0,ksize=-1)#高亮部分就是字体区域
    gradX=np.absolute(gradX)#取绝对值
    (minVal,maxVal)=(np.min(gradX),np.max(gradX))
    gradX=(255*(gradX-minVal)/(maxVal-minVal)).astype('uint8')#归一化并转换为uint8
    gradX=cv2.morphologyEx(gradX,cv2.MORPH_CLOSE,rect_kernel)#闭运算，填补字体区域
    _,thresh=cv2.threshold(gradX,0,255,cv2.THRESH_BINARY|cv2.THRESH_OTSU)
    #0只是占位符，可以填任何值，运行时会被cv2.THRESH_OTSU（自动获取阈值）覆盖
    #发现得到的图像还是有孔洞，需要闭运算
    thresh=cv2.morphologyEx(thresh,cv2.MORPH_CLOSE,sq_kernel)
    thresh_half=thresh[thresh.shape[0]//2:,:]
    cnt_cc,_=cv2.findContours(thresh_half,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    for cnt in cnt_cc:
        cnt[:,:,1]+=thresh.shape[0]//2#把处理的下半部分的轮廓的y坐标偏移

    locs=[]
    std_r=3.25#基准宽高比
    std_w=127#基准宽
    std_h=39#基准高
    ratio_coeff=0.25#宽高比允许误差系数
    size_coeff=0.25#宽高允许误差系数
    for i,c in enumerate(cnt_cc):
        x,y,w,h=cv2.boundingRect(c)
        r=w/h
        if r>std_r*(1-ratio_coeff) and r<std_r*(1+ratio_coeff):
            if(w>std_w*(1-size_coeff) and w<std_w*(1+size_coeff)and(h>std_h*(1-size_coeff) and h<std_h*(1+size_coeff))):#127和39是测量值
                locs.append((x,y,w,h))
    locs=sorted(locs,key=lambda n:n[0],reverse=False)
    print(locs)
    
    output=[]
    for i,(gX,gY,gW,gH) in enumerate(locs):
        groupOutput=[]
        group=gray_cc[gY-5:gY+gH+5,gX-5:gX+gW+5]
        group=cv2.threshold(group,0,255,cv2.THRESH_BINARY|cv2.THRESH_OTSU)[1]#另一种写法，不需要输出占位符
        cnt_digit,_=cv2.findContours(group,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cnt_digit=list(cnt_digit)
        cnt_digit.sort(key=lambda c:cv2.boundingRect(c)[0],reverse=False)
        for c in cnt_digit:
            (x,y,w,h)=cv2.boundingRect(c)
            roi=group[y:y+h,x:x+w]#按顺序选择一个原图像的数字
            roi=cv2.resize(roi,(57,88))#调整尺寸
            scores=[]#存储该数字的匹配得分
            for i,digitROI in digits.items():#遍历模板，进行匹配
                result=cv2.matchTemplate(roi,digitROI,cv2.TM_CCOEFF_NORMED)#采用相关系数匹配，结果越大匹配越好
                (_,score,_,_)=cv2.minMaxLoc(result)#取最大值作为匹配得分
                scores.append(score)#存储十个模板与该数字的匹配得分
            groupOutput.append(str(np.argmax(scores)))
        cv2.rectangle(credit_card,(gX-5,gY-5),(gX+gW+5,gY+gH+5),(0,0,255),2)
        cv2.putText(credit_card," ".join(groupOutput),(gX,gY-15),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)
        #putText有七个参数，分别是图像、文本、左上角坐标、字体、字号、颜色、线宽
        #其中"".join(groupOutput)是将列表用" "里的内容连接成字符串
        #字体是cv2.FONT_HERSHEY_SIMPLEX，字号是0.8，颜色是(0,0,255)，线宽是2
        output.extend(groupOutput)
    print("Credit Card Type:{}".format(FIRST_NUMBER[output[0]]))
    print("Credit Card Number:{}".format("".join(output)))
    return credit_card,FIRST_NUMBER[output[0]],"".join(output)

#声明全局变量
img_path=""
tk_display_img=None

def select_img():#按钮1函数：选择图像
    global img_path#设置成全局变量，可以在其他函数中调用
    path=filedialog.askopenfilename(
        title="请选择信用卡图像",
        filetypes=[("图片文件","*.jpg;*.png;*.jpeg")]#限定文件类型
    )
    if path:
        img_path=path
        file_name=path.split("/")[-1]#按斜杠/分割split路径path，取倒序第一位[-1]，即最后一部分：文件名
        tip_label.config(text="已选择图像：{}".format(file_name))
    else:
        tip_label.config(text="未选择图像")

def run_cc():
    global img_path,tk_display_img
    if not img_path:
        tip_label.config(text="未选择图像，请先选择图片")
        return
    credit_card,credit_card_type,credit_card_number=credit_card_identification(img_path)
    rgb_img=cv2.cvtColor(credit_card,cv2.COLOR_BGR2RGB)#tkinter只支持RGB格式
    resize_rgb=cv2.resize(rgb_img,(480,288))#调整尺寸
    pil_obj=Image.fromarray(resize_rgb)#tkinter只支持PIL格式,所以需要转换
    tk_display_img=ImageTk.PhotoImage(pil_obj)#把PIL图像再次转换成Tkinter专用图片对象，这是窗口能加载的图片的最终格式
    show_area.config(image=tk_display_img)
    tip_label.config(text="信用卡类型:{}\n信用卡号码:{}".format(credit_card_type,credit_card_number))

#创建主窗口
bgc="#f1dfeb"#背景色统一调整
fgc="#3B5488"#文字色统一调整
root=tk.Tk()
root.title("信用卡数字识别程序")
root.geometry("800x600")
root.config(bg=bgc)
#顶部大字标题
title_lable=tk.Label(
    root,
    text="欢迎进入信用卡数字识别程序",
    font=("华文行楷",30),
    bg=bgc,
    fg="#000000",
    width=40
)
title_lable.pack(pady=25)#上下外边距20像素

#中间显示图像区域
img_container=tk.Frame(root,bg=bgc,width=480,height=288)
img_container.pack_propagate(False)#禁止内部图片改变外层Frame的大小
img_container.pack(pady=20)
show_area=tk.Label(img_container,
                   bg=bgc,
                   )
show_area.pack()

#按钮容器，用于横向放置两个按钮和文字
btn_frame=tk.Frame(root,
                   bg=bgc)
btn_frame.pack(pady=60)

#按钮1：选择图像
btn_choose=tk.Button(
    btn_frame,
    text="选择图像",
    command=select_img,
    font=("微软雅黑",13),
    bg=bgc,
    fg=fgc
)

#网格摆放：行,列，左右间距,上下间距
btn_choose.grid(row=0,column=0)

#按钮中间文字标签
tip_label=tk.Label(
    btn_frame,
    text="未选择图像",
    font=("微软雅黑",13),
    bg=bgc,
    fg=fgc,
    width=30
)
tip_label.grid(row=0,column=1)

#按钮2：识别
btn_run=tk.Button(
    btn_frame,
    text="识别",
    command=run_cc,
    font=("微软雅黑",13),
    bg=bgc,
    fg=fgc,
    width=10
)
btn_run.grid(row=0,column=2)

#运行主窗口
root.mainloop()