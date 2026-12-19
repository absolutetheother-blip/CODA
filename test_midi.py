import mido

ports = mido.get_input_names()
print("可用MIDI输入端口：", ports)

if not ports:
    raise SystemExit("没有发现MIDI设备，请检查连接和驱动。")

port_index = int(input("输入端口编号，从0开始："))

with mido.open_input(ports[port_index]) as port:
    print("请弹琴，按 Ctrl+C 结束。")
    try:
        for msg in port:
            print(msg)
    except KeyboardInterrupt:
        pass
