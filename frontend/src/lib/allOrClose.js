// 여러 개를 동시에 만들 때, 하나라도 실패하면 바로 오류를 던진다 (나머지를 기다리지 않음).
// 이미 만들어졌거나 실패 뒤에 만들어지는 것은 close()로 닫아서 남기지 않는다.
// MediaPipe Hand / Pose Landmarker 준비에 쓴다 (landmarkers.js)
export async function allOrClose(promises) {
  let failed = false
  const created = []
  const tracked = promises.map((promise) =>
    promise.then((value) => {
      if (failed) value.close()
      else created.push(value)
      return value
    }),
  )
  try {
    return await Promise.all(tracked)
  } catch (err) {
    failed = true
    for (const value of created) value.close()
    throw err
  }
}
