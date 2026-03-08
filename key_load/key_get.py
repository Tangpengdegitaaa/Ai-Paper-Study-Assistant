import os
import json
import getpass  # 添加这一行！



def load_key(keyname:str) -> str: #这是一个安全读取/存储API密钥等敏感信息的工具函数
    file_name = os.path.dirname(__file__)+"/Keys.json"  #os.path.dirname(__file__)：获取当前脚本文件所在的目录
                                                        #拼接成完整路径：当前目录/Keys.json 作用：在代码同级目录下创建Keys.json文件存储密钥
    if os.path.exists(file_name):
        with open(file_name,"r") as file:   #以只读模式打开文件       
            Key = json.load(file) #json.load()：将JSON内容解析为Python字典
        if keyname in Key and Key[keyname]:
            return str(Key[keyname])
        else:
            keyval=getpass.getpass("配置文件中没有相应就，请输入对应配置信息:").strip()
            Key[keyname] = keyval
            with open(file_name,"w") as file:
                json.dump(Key,file,indent=4)
            return str(keyval)
    else:
        keyval=getpass.getpass("没有配置文件，建立配置文件，输入对应配置信息:").strip()
        Key ={
            keyname:keyval
        }
        with open(file_name,"w") as file:
            json.dump(Key,file,indent=4)
        return str(keyval)
if __name__ == "__main__":
    print(load_key("BAILIAN_API_KEY"))