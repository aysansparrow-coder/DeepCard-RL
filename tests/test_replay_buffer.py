from memory.replay_buffer import ReplayBuffer



buffer = ReplayBuffer(
    capacity=100
)


buffer.push(
    [1,2,3],
    0,
    1,
    [4,5,6],
    False
)


buffer.push(
    [7,8,9],
    2,
    -1,
    [10,11,12],
    True
)



print("Buffer size:")
print(len(buffer))


print("\nSample:")
print(
    buffer.sample(1)
)