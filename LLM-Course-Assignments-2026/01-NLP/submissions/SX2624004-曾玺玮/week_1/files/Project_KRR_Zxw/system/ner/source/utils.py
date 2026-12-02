import logging
import pickle


class MyLogger(logging.Logger):

    def __init__(self, filename=None, stream=None):
        super(MyLogger, self).__init__("client_log")

        # Log等级总开关
        self.setLevel(logging.INFO)
        # 定义handler的输出格式
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(filename)s[line:%(lineno)d] - %(levelname)s: %(message)s")

        if stream:
            stream_handler = logging.StreamHandler()
            stream_handler.setFormatter(formatter)
            self.addHandler(stream_handler)

        if filename:
            file_handler = logging.FileHandler(filename=filename, encoding="utf-8")
            file_handler.setFormatter(formatter)
            self.addHandler(file_handler)


def load_file(fp: str, sep: str = None, name_tuple=None):
    with open(fp, "r", encoding="utf-8") as f:
        lines = f.readlines()
        if sep:
            if name_tuple:
                return map(name_tuple._make, [line.strip().split(sep) for line in lines])
            else:
                return [line.strip().split(sep) for line in lines]
        else:
            return lines


def load_pkl(fp):
    with open(fp, 'rb') as f:
        data = pickle.load(f)
        return data


def save_pkl(data, fp):
    with open(fp, 'wb') as f:
        pickle.dump(data, f)
