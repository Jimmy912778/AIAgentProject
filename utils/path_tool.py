'''
为整个项目提供统一的绝对路径
'''

import os

def get_project_root_path() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def get_file_path(file_name) -> str:
    return os.path.join(get_project_root_path(), file_name)

if __name__ == '__main__':
    print(get_project_root_path())  #d:\AIagent\AIAgentProject
    print(get_file_path('config/config.py'))    #d:\AIagent\AIAgentProject\config/config.py