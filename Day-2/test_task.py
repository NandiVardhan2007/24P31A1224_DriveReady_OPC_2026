from task import classify, extract_order

print(classify("the compost was wet and smelly"))
print(classify("do u have soil mix in 5kg?"))
order = extract_order("Hi, Ramesh from Sri Nursery, KPHB. 200 bags 20kg soil-mix, deliver on 5th Dec")
print(order)
print(order["bags"] * 100)      # a real number, ready for maths